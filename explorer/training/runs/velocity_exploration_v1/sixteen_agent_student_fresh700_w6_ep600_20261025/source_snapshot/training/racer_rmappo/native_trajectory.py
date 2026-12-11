"""ROS-free quintic B-spline planning and independent continuous safety checks.

Only NumPy/PyTorch are needed. Geometry comes from the received observed-map
snapshot; scene truth is never a planning input. The optimizer is heuristic;
only independently certified trajectories may be passed to the executor.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
import torch

from .exploration_mapping import FREE, MapSnapshot


@dataclass(frozen=True)
class VehicleLimits:
    dimensions_m: tuple[float, float, float]
    cruise: float
    speed: float
    ascent: float
    descent: float
    acceleration: float
    yaw_rate: float
    obstacle_gap: float
    peer_gap: float

    def __post_init__(self):
        values=(*self.dimensions_m,self.cruise,self.speed,self.ascent,self.descent,
                self.acceleration,self.yaw_rate,self.obstacle_gap,self.peer_gap)
        if len(self.dimensions_m)!=3 or not all(math.isfinite(x) and x>0 for x in values):
            raise ValueError("vehicle limits must be positive and finite")
        if self.cruise>self.speed or max(self.ascent,self.descent)>self.speed:
            raise ValueError("inconsistent cruise/vertical and total speed limits")

    @classmethod
    def from_config(cls,cfg):
        g,m,c=cfg['geometry'],cfg['motion'],cfg['clearance']
        if c['inter_drone_distance_reference']!='surface_to_surface':
            raise ValueError("this profile requires confirmed hull-to-hull peer clearance")
        return cls(tuple(g[k] for k in ('length_m','width_m','height_m')),
                   m['cruise_speed_mps'],m['max_speed_mps'],m['max_ascent_speed_mps'],
                   m['max_descent_speed_mps'],m['max_acceleration_mps2'],m['max_yaw_rate_rps'],
                   c['obstacle_surface_gap_m'],c['inter_drone_distance_m'])

    @property
    def radius(self):
        return math.sqrt(sum(x*x for x in self.dimensions_m))/2

    @property
    def obstacle_center_distance(self):
        return self.radius+self.obstacle_gap

    def peer_center_distance(self,peer_radius):
        if not math.isfinite(peer_radius) or peer_radius<=0:
            raise ValueError("invalid peer radius")
        return self.radius+peer_radius+self.peer_gap


def open_knots(n,degree,duration):
    if n<2*degree+1 or degree<1 or not math.isfinite(duration) or duration<=0:
        raise ValueError("invalid spline size/duration")
    return np.r_[np.zeros(degree+1),np.linspace(0,duration,n-degree+1)[1:-1],
                 np.full(degree+1,duration)]


def basis_matrix(knots,degree,times):
    """Cox-de Boor basis; knots may be derivative-trimmed, endpoint included."""
    t=np.atleast_1d(times).astype(float)
    knots=np.asarray(knots,dtype=float)
    end=knots[-degree-1] if degree else knots[-1]
    t=np.clip(t,knots[degree],end)
    b=((t[:,None]>=knots[:-1])&(t[:,None]<knots[1:])).astype(float)
    for d in range(1,degree+1):
        count=len(knots)-d-1
        left=knots[d:d+count]-knots[:count]
        right=knots[d+1:d+count+1]-knots[1:count+1]
        x=np.divide(t[:,None]-knots[:count],left,out=np.zeros((len(t),count)),where=left>0)
        y=np.divide(knots[d+1:d+count+1]-t[:,None],right,out=np.zeros((len(t),count)),where=right>0)
        b=x*b[:,:count]+y*b[:,1:count+1]
    at_end=t>=end
    b[at_end,:]=0
    b[at_end,-1]=1
    return b


def derivative_controls(knots,controls,degree,order=1):
    k=np.asarray(knots,dtype=float)
    q=np.asarray(controls,dtype=float)
    for _ in range(order):
        if degree<=0:
            raise ValueError("derivative order exceeds degree")
        indices=np.arange(len(q)-1)
        denom=k[indices+degree+1]-k[indices+1]
        if (denom<=0).any():
            raise ValueError("non-differentiable knot multiplicity")
        q=degree*np.diff(q,axis=0)/denom.reshape((-1,)+(1,)*(q.ndim-1))
        k=k[1:-1]
        degree-=1
    return k,q,degree


@dataclass(frozen=True)
class Reference:
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    yaw: float
    yaw_rate: float


class BSplineTrajectory:
    degree=5
    def __init__(self,knots,positions,yaws,start_time,*,drone_id='drone_0',
                 trajectory_id='trajectory_0',episode_id='episode_0',map_revision=0,frame_id='world'):
        self.knots=np.array(knots,dtype=float,copy=True)
        self.positions=np.array(positions,dtype=float,copy=True)
        self.yaws=np.array(yaws,dtype=float,copy=True)
        self.start_time=float(start_time)
        n=len(self.positions)
        if (self.positions.shape!=(n,3) or self.yaws.shape!=(n,) or len(self.knots)!=n+6
                or n<11 or not np.isfinite(self.positions).all() or not np.isfinite(self.yaws).all()
                or not np.isfinite(self.knots).all() or not math.isfinite(self.start_time)
                or (np.diff(self.knots)<0).any() or self.knots[0]!=0 or self.knots[-1]<=0):
            raise ValueError("invalid timed spline")
        if not np.all(self.knots[:6]==0) or not np.all(self.knots[-6:]==self.knots[-1]):
            raise ValueError("expected clamped quintic knots")
        self.duration=float(self.knots[-1])
        self.drone_id,self.trajectory_id=drone_id,trajectory_id
        self.episode_id,self.map_revision,self.frame_id=episode_id,map_revision,frame_id
        self._derivatives=[derivative_controls(self.knots,self.positions,5,o) for o in (1,2)]
        self._yaw_derivative=derivative_controls(self.knots,self.yaws,5)
        for a in (self.knots,self.positions,self.yaws):
            a.setflags(write=False)

    @property
    def end_time(self):
        return self.start_time+self.duration

    def sample(self,time_s):
        if not math.isfinite(time_s) or time_s<self.start_time-1e-6:
            raise ValueError("reference predates trajectory")
        t=min(max(time_s-self.start_time,0.),self.duration)
        b=basis_matrix(self.knots,5,[t])
        p=(b@self.positions)[0]
        yaw=float((b@self.yaws)[0])
        vals=[(basis_matrix(k,d,[t])@q)[0] for k,q,d in self._derivatives]
        k,q,d=self._yaw_derivative
        rate=float((basis_matrix(k,d,[t])@q)[0])
        if time_s>self.end_time+1e-6:
            # Extension is allowed only for a declared stop endpoint.
            if max(np.linalg.norm(vals[0]),np.linalg.norm(vals[1]),abs(rate))>1e-6:
                raise ValueError("cannot hold a moving endpoint")
            vals=[np.zeros(3),np.zeros(3)];rate=0.
        return Reference(p,vals[0],vals[1],yaw,rate)

    def derivative_bounds(self):
        v=self._derivatives[0][1];a=self._derivatives[1][1];w=self._yaw_derivative[1]
        return dict(speed=float(np.linalg.norm(v,axis=1).max()),
                    ascent=float(max(0.,v[:,2].max())),descent=float(max(0.,-v[:,2].min())),
                    acceleration=float(np.linalg.norm(a,axis=1).max()),yaw_rate=float(np.abs(w).max()))

    def to_dict(self):
        return dict(schema='native_bspline_v1',drone_id=self.drone_id,trajectory_id=self.trajectory_id,
                    episode_id=self.episode_id,map_revision=self.map_revision,frame_id=self.frame_id,
                    start_time_s=self.start_time,duration_s=self.duration,degree=5,
                    knots=self.knots.tolist(),position_controls=self.positions.tolist(),
                    yaw_controls=self.yaws.tolist(),derivative_bounds=self.derivative_bounds())


class ObservedMapGeometry:
    """Exact distance to the union of blocked voxel boxes, capped for local queries.

    Unknown and the exterior of the map are blocked. This geometric checker is
    independent of the optimizer's objective and does not sample scene truth.
    """
    def __init__(self,snapshot:MapSnapshot):
        self.snapshot=snapshot
        self.spec=snapshot.spec
        self.blocked=np.array(snapshot.state!=FREE,copy=True)

    def clearance(self,point,cap):
        p=np.asarray(point,dtype=float)
        if p.shape!=(3,) or not np.isfinite(p).all() or not math.isfinite(cap) or cap<=0:
            raise ValueError("invalid clearance query")
        boundary=float(min(np.min(p-self.spec.origin),np.min(self.spec.upper-p)))
        if boundary<=0:
            return boundary
        lo=np.maximum(np.floor((p-cap-self.spec.origin)/self.spec.resolution).astype(int),0)
        hi=np.minimum(np.floor((p+cap-self.spec.origin)/self.spec.resolution).astype(int)+1,self.spec.shape)
        indices=np.argwhere(self.blocked[tuple(slice(a,b) for a,b in zip(lo,hi))])+lo
        distance=min(cap,boundary)
        if len(indices):
            centers=np.asarray(self.spec.origin)+(indices+.5)*self.spec.resolution
            offsets=np.maximum(np.abs(centers-p)-self.spec.resolution/2,0.)
            distance=min(distance,float(np.linalg.norm(offsets,axis=1).min()))
        return distance

    def local_blocked_centers(self,points,margin):
        pts=np.asarray(points)
        lo=np.maximum(np.floor((pts.min(axis=0)-margin-self.spec.origin)/self.spec.resolution).astype(int),0)
        hi=np.minimum(np.floor((pts.max(axis=0)+margin-self.spec.origin)/self.spec.resolution).astype(int)+1,self.spec.shape)
        idx=np.argwhere(self.blocked[tuple(slice(a,b) for a,b in zip(lo,hi))])+lo
        return np.asarray(self.spec.origin)+(idx+.5)*self.spec.resolution


@dataclass(frozen=True)
class PeerIntent:
    trajectory: BSplineTrajectory
    radius_m: float
    received_time_s: float
    valid_until_s: float


FLIGHT_BOUND_NUMERICAL_TOLERANCE_M=1e-9


def flight_bounds_arrays(flight_bounds):
    box=np.asarray(flight_bounds,dtype=float)
    if box.shape!=(2,3) or not np.isfinite(box).all() or np.any(box[0]>=box[1]):
        raise ValueError('invalid flight bounds')
    return box[0],box[1]


def within_flight_bounds(positions,flight_bounds):
    lo,hi=flight_bounds_arrays(flight_bounds);p=np.asarray(positions,dtype=float)
    if p.shape[-1:]!=(3,) or not np.isfinite(p).all():return False
    return bool(np.all((p>=lo-FLIGHT_BOUND_NUMERICAL_TOLERANCE_M)&(p<=hi+FLIGHT_BOUND_NUMERICAL_TOLERANCE_M)))


def tracking_reference_bounds(physical_bounds,tracking_margin):
    """Reserve a tracking-error ball inside the unchanged physical center box.

    Call once at the environment boundary, then use this same box for candidate
    generation, routes, spline certificates, brakes and holds. Telemetry must
    continue to test the original physical box.
    """
    if not math.isfinite(tracking_margin) or tracking_margin<0:
        raise ValueError('tracking margin must be finite and nonnegative')
    lo,hi=flight_bounds_arrays(physical_bounds)
    return flight_bounds_arrays((lo+tracking_margin,hi-tracking_margin))


def certify_flight_bounds(trajectory,flight_bounds):
    """Control-hull proof for the entire spline, not sampled reference points.

    Bounds constrain the reference center; physical tracking/out-of-bounds
    checks remain independent. A hull outside the box is conservatively rejected.
    """
    if flight_bounds is None:return dict(passed=True,reason='NO_FLIGHT_BOUNDS_REQUESTED')
    lo,hi=flight_bounds_arrays(flight_bounds)
    return dict(passed=within_flight_bounds(trajectory.positions,(lo,hi)),
        reason='FLIGHT_BOUNDS_CONTROL_HULL',lower_m=lo.tolist(),upper_m=hi.tolist(),
        control_lower_m=trajectory.positions.min(axis=0).tolist(),
        control_upper_m=trajectory.positions.max(axis=0).tolist(),
        numerical_tolerance_m=FLIGHT_BOUND_NUMERICAL_TOLERANCE_M)


def certify_trajectory(trajectory,geometry,limits,*,tracking_margin=.15,peers=(),max_peer_age_s=1.,
                       interval_s=.25,min_interval_s=.001,from_time_s=None,flight_bounds=None):
    """Lipschitz bounds certify ENTIRE time intervals, not just sample points."""
    if tracking_margin<0 or not math.isfinite(tracking_margin) or min_interval_s<=0 or interval_s<=0:
        raise ValueError("invalid certificate parameters")
    t=trajectory
    snap=geometry.snapshot
    begin=t.start_time if from_time_s is None else max(float(from_time_s),t.start_time)
    if not math.isfinite(begin) or begin>t.end_time+1e-6:
        raise ValueError("invalid trajectory check time")
    if snap.episode_id!=t.episode_id or snap.spec.frame_id!=t.frame_id or snap.revision<t.map_revision:
        return dict(passed=False,reason='MAP_IDENTITY_MISMATCH')
    flight_certificate=certify_flight_bounds(t,flight_bounds)
    if not flight_certificate['passed']:
        return dict(passed=False,reason='FLIGHT_BOUNDS_UNCERTIFIED',flight_bounds=flight_certificate)
    bounds=t.derivative_bounds()
    allowed=dict(speed=limits.speed,ascent=limits.ascent,descent=limits.descent,
                 acceleration=limits.acceleration,yaw_rate=limits.yaw_rate)
    if any(bounds[k]>allowed[k]+1e-7 for k in allowed):
        return dict(passed=False,reason='DYNAMIC_LIMIT',bounds=bounds)
    for peer in peers:
        p=peer.trajectory
        if (p.drone_id==t.drone_id or p.episode_id!=t.episode_id or p.frame_id!=t.frame_id
            or not math.isfinite(peer.received_time_s) or not math.isfinite(peer.valid_until_s)
            or peer.received_time_s>begin+1e-6 or begin-peer.received_time_s>max_peer_age_s
            or p.start_time>begin+1e-6 or peer.valid_until_s<t.end_time
            or not math.isfinite(peer.radius_m) or peer.radius_m<=0):
            return dict(passed=False,reason='PEER_IDENTITY_OR_TIME_INVALID')
        # An extension beyond end_time must explicitly end at rest.
        try:
            p.sample(peer.valid_until_s)
        except ValueError:
            return dict(passed=False,reason='PEER_EXTENSION_NOT_HOLDABLE')
    required=limits.obstacle_center_distance+tracking_margin
    steps=max(1,int(math.ceil(max(0,t.end_time-begin)/interval_s)))
    edges=np.linspace(begin,t.end_time,steps+1)
    pending=list(zip(edges[:-1],edges[1:]))
    checked=0
    lower_gap=math.inf
    peer_lower=math.inf
    while pending:
        a,b=pending.pop();mid=(a+b)/2
        ref=t.sample(mid);reach=bounds['speed']*(b-a)/2
        distance=geometry.clearance(ref.position,required+reach+.01)
        if distance<required-1e-8:
            return dict(passed=False,reason='BLOCKED_OR_UNKNOWN',time_s=mid,center_clearance_m=distance)
        interval_ok=distance>=required+reach
        interval_peer_lower=math.inf
        for peer in peers:
            other=peer.trajectory.sample(mid)
            peer_req=limits.peer_center_distance(peer.radius_m)+2*tracking_margin
            reach_peer=(bounds['speed']+peer.trajectory.derivative_bounds()['speed'])*(b-a)/2
            dist=float(np.linalg.norm(ref.position-other.position))
            if dist<peer_req-1e-8:
                return dict(passed=False,reason='PEER_SEPARATION',time_s=mid,center_distance_m=dist)
            interval_ok &= dist>=peer_req+reach_peer
            interval_peer_lower=min(interval_peer_lower,dist-reach_peer-limits.radius-peer.radius_m)
        if interval_ok:
            checked+=1
            lower_gap=min(lower_gap,distance-reach-limits.radius)
            peer_lower=min(peer_lower,interval_peer_lower)
        elif b-a<=min_interval_s:
            return dict(passed=False,reason='UNRESOLVED_INTERVAL',time_s=mid)
        else:
            pending.extend(((a,mid),(mid,b)))
    return dict(passed=True,reason='CERTIFIED',intervals=checked,bounds=bounds,
                obstacle_surface_gap_lower_bound_m=lower_gap,
                peer_surface_gap_lower_bound_m=peer_lower if peers else None,
                checked_map_revision=snap.revision,tracking_margin_m=tracking_margin,
                **({'flight_bounds':flight_certificate} if flight_bounds is not None else {}))


def _path_samples(points,count):
    points=np.asarray(points,dtype=float)
    length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    keep=np.r_[True,np.diff(length)>1e-9]
    points,length=points[keep],length[keep]
    return np.stack([np.interp(np.linspace(0,length[-1],count),length,points[:,axis]) for axis in range(3)],axis=1)


def _start_controls(q,knots,velocity,acceleration):
    k=5
    d1=knots[k+1]-knots[1]
    d2=knots[k+2]-knots[2]
    q[1]=q[0]+np.asarray(velocity)*d1/k
    q[2]=q[1]+(np.asarray(velocity)+np.asarray(acceleration)*d1/(k-1))*d2/k


def plan_bspline(snapshot,route,limits,*,start_yaw,goal_yaw,start_time,velocity=(0.,0.,0.),
                 acceleration=(0.,0.,0.),tracking_margin=.15,peers=(),drone_id='drone_0',
                 trajectory_id='plan_0',max_iterations=60,acceleration_fraction=.85,flight_bounds=None):
    """Optimize control points, stretch time to certify derivative limits, then check geometry."""
    if not math.isfinite(acceleration_fraction) or not 0 < acceleration_fraction <= 1:
        raise ValueError("invalid reference acceleration fraction")
    if route.status!='OK' or route.map_revision!=snapshot.revision or len(route.points)<1:
        return None,dict(passed=False,reason='INVALID_ROUTE')
    geometry=ObservedMapGeometry(snapshot)
    required=limits.obstacle_center_distance+tracking_margin
    for p in (route.points[0],route.points[-1]):
        if flight_bounds is not None and not within_flight_bounds(p,flight_bounds):
            return None,dict(passed=False,reason='ENDPOINT_OUTSIDE_FLIGHT_BOUNDS')
        if geometry.clearance(p,required+.01)<required:
            return None,dict(passed=False,reason='UNSAFE_ENDPOINT')
    n=14
    yaw_delta=math.atan2(math.sin(goal_yaw-start_yaw),math.cos(goal_yaw-start_yaw))
    duration=max(2.,route.length_m/limits.cruise+1.,abs(yaw_delta)/limits.yaw_rate+1.)
    anchor=_path_samples(route.points,n)
    yaw=np.linspace(start_yaw,start_yaw+yaw_delta,n)
    yaw[:3]=start_yaw;yaw[-3:]=start_yaw+yaw_delta
    torch.set_num_threads(min(torch.get_num_threads(),2))
    # Keep the geometric regularizer fixed across time-allocation attempts.
    # Physical jerk scales as T^-3. Reusing it without compensation changes
    # the optimizer's shape objective every time T grows and can create larger
    # vertical oscillations while trying to slow the trajectory down.
    shape_duration=duration
    records=[]
    for attempt in range(4):
        knots=open_knots(n,5,duration)
        q=anchor.copy();q[:3]=anchor[0];q[-3:]=anchor[-1]
        _start_controls(q,knots,velocity,acceleration)
        times=np.linspace(0,duration,64)
        b=torch.tensor(basis_matrix(knots,5,times),dtype=torch.float64)
        dk,dq,degree=derivative_controls(knots,np.eye(n),5,3)
        jerk=torch.tensor((basis_matrix(dk,degree,times)@dq)*(duration/shape_duration)**3,
                          dtype=torch.float64)
        guide=torch.tensor(_path_samples(route.points,len(times)),dtype=torch.float64)
        blocked=geometry.local_blocked_centers(route.points,required+2.)
        obstacles=torch.tensor(blocked,dtype=torch.float64)
        lower=torch.tensor(snapshot.spec.origin,dtype=torch.float64)
        upper=torch.tensor(snapshot.spec.upper,dtype=torch.float64)
        begin=torch.tensor(q[:3],dtype=torch.float64)
        end=torch.tensor(q[-3:],dtype=torch.float64)
        internal=torch.tensor(q[3:-3],dtype=torch.float64,requires_grad=True)
        box=None if flight_bounds is None else tuple(torch.tensor(x,dtype=torch.float64) for x in flight_bounds_arrays(flight_bounds))
        # Constrain optimization variables. Do not clamp evaluated references
        # after planning: that would invalidate velocity/acceleration continuity.
        def bounded_internal():
            return internal if box is None else torch.maximum(torch.minimum(internal,box[1]),box[0])
        optimizer=torch.optim.LBFGS([internal],lr=.8,max_iter=max_iterations,line_search_fn='strong_wolfe',
                                   tolerance_grad=1e-7,tolerance_change=1e-10)
        def objective():
            controls=torch.cat((begin,bounded_internal(),end))
            points=b@controls
            distance=torch.minimum((points-lower).amin(dim=1),(upper-points).amin(dim=1))
            if len(obstacles):
                offsets=torch.relu(torch.abs(points[:,None,:]-obstacles[None,:,:])-snapshot.spec.resolution/2)
                d=torch.sqrt((offsets**2).sum(dim=2)+1e-12).amin(dim=1)
                distance=torch.minimum(distance,d)
            smooth=((jerk@controls)**2).sum(dim=1).mean()
            guide_loss=((points-guide)**2).sum(dim=1).mean()
            collision=torch.relu(required+.10-distance).square().mean()
            return .02*smooth+guide_loss+200.*collision
        initial=float(objective().detach())
        def closure():
            optimizer.zero_grad()
            loss=objective();loss.backward();return loss
        optimizer.step(closure)
        final=float(objective().detach())
        q=np.concatenate((q[:3],bounded_internal().detach().numpy(),q[-3:]))
        if not np.isfinite(q).all() or not math.isfinite(final):
            return None,dict(passed=False,reason='NONFINITE_OPTIMIZER')
        t=BSplineTrajectory(knots,q,yaw,start_time,drone_id=drone_id,trajectory_id=trajectory_id,
                            episode_id=snapshot.episode_id,map_revision=snapshot.revision,frame_id=snapshot.spec.frame_id)
        bounds=t.derivative_bounds()
        # Conservative planning headroom; actual physics is separately monitored.
        scale=max(1.,bounds['speed']/min(limits.cruise,.85*limits.speed),
                  bounds['ascent']/(.85*limits.ascent),bounds['descent']/(.85*limits.descent),
                  math.sqrt(bounds['acceleration']/(acceleration_fraction*limits.acceleration)),
                  bounds['yaw_rate']/(.75*limits.yaw_rate))
        records.append(dict(duration_s=duration,initial_cost=initial,final_cost=final,time_scale=scale))
        if scale>1.001:
            duration*=scale*1.02
            continue
        certificate=certify_trajectory(t,geometry,limits,tracking_margin=tracking_margin,peers=peers,flight_bounds=flight_bounds)
        certificate['optimization']=records
        return (t if certificate['passed'] else None),certificate
    return None,dict(passed=False,reason='TIME_SCALING_FAILED',optimization=records)


def plan_braking_trajectory(snapshot,position,velocity,yaw,yaw_rate,start_time,limits,
                            *,tracking_margin=.15,trajectory_id='brake',drone_id='drone_0',peers=(),acceleration_fraction=.85,flight_bounds=None):
    """Continuous-velocity stop with v(s)=v0*(1-3s²+2s³); certify before use.

    An infeasible stop is explicitly rejected, never returned as a safe WAIT.
    Caller must retain a valid fallback trajectory or stop the diagnostic run.
    """
    if not math.isfinite(acceleration_fraction) or not 0 < acceleration_fraction <= 1:
        raise ValueError("invalid reference acceleration fraction")
    p=np.asarray(position,dtype=float);v=np.asarray(velocity,dtype=float)
    nominal_duration=max(1.,2.*np.linalg.norm(v)/limits.acceleration)
    geometry=ObservedMapGeometry(snapshot)

    def attempt(duration):
        for _ in range(4):
            knots=open_knots(14,5,duration)
            times=np.array([np.mean(knots[i+1:i+6]) for i in range(14)])
            u=times/duration
            progress=u-u**3+.5*u**4
            q=np.linalg.solve(basis_matrix(knots,5,times),p[None,:]+duration*progress[:,None]*v)
            y=np.linalg.solve(basis_matrix(knots,5,times),yaw+duration*progress*yaw_rate)
            t=BSplineTrajectory(knots,q,y,start_time,drone_id=drone_id,trajectory_id=trajectory_id,
                                episode_id=snapshot.episode_id,map_revision=snapshot.revision,frame_id=snapshot.spec.frame_id)
            bounds=t.derivative_bounds()
            if bounds['acceleration']>limits.acceleration*acceleration_fraction:
                duration*=bounds['acceleration']/(limits.acceleration*acceleration_fraction)*1.02
                continue
            report=certify_trajectory(t,geometry,limits,tracking_margin=tracking_margin,peers=peers,flight_bounds=flight_bounds)
            return (t if report['passed'] else None),report
        return None,dict(passed=False,reason='BRAKE_TIME_SCALING_FAILED')

    trajectory,report=attempt(nominal_duration)
    # Keep already certified stops unchanged. A one-second low-speed stop can
    # drift beyond the observed free neighborhood despite a feasible shorter stop.
    # The compact attempt retains the same acceleration headroom, geometry and
    # peer checks; its 0.25 s floor spans five 20 Hz control intervals.
    compact_duration=max(.25,2.*np.linalg.norm(v)/limits.acceleration)
    if (trajectory is None and report.get('reason') in ('BLOCKED_OR_UNKNOWN','FLIGHT_BOUNDS_UNCERTIFIED')
            and compact_duration<nominal_duration):
        compact,compact_report=attempt(compact_duration)
        if compact is not None and compact.duration<nominal_duration:
            compact_report['shortened_brake']=dict(nominal_duration_s=nominal_duration,
                actual_duration_s=compact.duration,nominal_rejection=report)
            return compact,compact_report
    return trajectory,report
