#!/usr/bin/env python3
"""Plot saved S1/S2 evidence only; never synthesize unexplored geometry."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Rectangle


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    report=json.loads(args.report.read_text())
    output=args.output or args.report.parent/"summary.png"
    initial=np.load(args.report.parent/"initial_map.npz")
    final=np.load(args.report.parent/"final_map.npz")
    pose=report["goal_request"]["pose"]
    goal=np.array(pose["position_m"])
    rows=report["trace"]
    positions=np.array([report["frames"][0]["position_m"],*[r["position_m"] for r in rows]])
    origin=initial["origin"]
    resolution=float(initial["resolution"])
    layer=int((goal[2]-origin[2])/resolution)
    z=origin[2]+(layer+.5)*resolution
    fig,axes=plt.subplots(2,2,figsize=(12,9),layout="constrained")
    colors=ListedColormap(["#d4d9e0","#ffffff","#38414c"])
    norm=BoundaryNorm([-1.5,-.5,.5,1.5],3)
    extent=[origin[0],origin[0]+initial["state"].shape[0]*resolution,
            origin[1],origin[1]+initial["state"].shape[1]*resolution]
    for ax,data,title in zip(axes[0],(initial,final),("Initial observed map","After actual flight + new depth")):
        im=ax.imshow(data["state"][:,:,layer].T,origin="lower",extent=extent,cmap=colors,norm=norm,interpolation="nearest")
        box=report.get("exploration_config",report.get("task_config"))["map"]
        lo,hi=box["surveyed_launch_min_m"],box["surveyed_launch_max_m"]
        ax.add_patch(Rectangle(lo[:2],hi[0]-lo[0],hi[1]-lo[1],fill=False,linestyle="--",edgecolor="#ae7b00",label="Surveyed launch prior"))
        if data is final and report.get("planner_backend")=="native_bspline":
            reference=np.array([r["reference_position_m"] for r in rows])
            ax.plot(reference[:,0],reference[:,1],"--",color="#9051a1",lw=1.5,label="Spline reference")
        if data is final:
            ax.plot(positions[:,0],positions[:,1],color="#007f8b",lw=2,label="Actual flight")
        route=np.array(report["route"]["points"])
        ax.plot(route[:,0],route[:,1],":",color="#1565c0",lw=1.5,label="A* route")
        ax.scatter(*positions[0,:2],s=40,color="#007f8b",marker="o",label="Start")
        ax.scatter(*goal[:2],s=85,color="#d35239",marker="*",label="Selected observation pose")
        ax.arrow(goal[0],goal[1],.65*np.cos(pose["yaw_rad"]),.65*np.sin(pose["yaw_rad"]),width=.02,head_width=.15,color="#d35239")
        ax.set(xlim=(-3,6),ylim=(-3,3),xlabel="World x (m)",ylabel="World y (m)",title=f"{title}; z = {z:.2f} m slice")
        ax.set_aspect("equal")
    axes[0,1].legend(fontsize=8,loc="upper right")
    cb=fig.colorbar(im,ax=axes[0,:],shrink=.6,ticks=[-1,0,1],pad=.01)
    cb.ax.set_yticklabels(["Unknown","Free","Occupied"])
    times=np.array([r["time_s"] for r in rows])
    errors=np.linalg.norm(positions[1:]-goal,axis=1)
    yaw_error=np.abs(np.arctan2(np.sin(pose["yaw_rad"]-np.array([r["yaw_rad"] for r in rows])),np.cos(pose["yaw_rad"]-np.array([r["yaw_rad"] for r in rows]))))
    axes[1,0].plot(times,errors,label="Position error (m)",color="#007f8b")
    axes[1,0].plot(times,yaw_error,label="Yaw error (rad)",color="#d35239")
    axes[1,0].axhline(.2,linestyle="--",color="#6a717d",label="Pose thresholds: 0.2 m / 0.2 rad")
    axes[1,0].set(xlabel="Simulation time (s)",ylabel="Error",title="Pose arrival is checked before observation completion")
    axes[1,0].legend(fontsize=8)
    frames=report["frames"]
    axes[1,1].step([f["stamp"]["time_s"] for f in frames],np.cumsum([f["fusion"]["new_sensor_voxels"] for f in frames]),where="post",color="#007f8b")
    axes[1,1].set(xlabel="Simulation time (s)",ylabel="Unique measured voxels",title="New sensor evidence (launch prior excluded; not coverage %)")
    for ax in axes[1]:
        ax.grid(alpha=.2)
    native=report.get("planner_backend")=="native_bspline"
    if native:
        for event in report.get("events",[]):
            axes[1,0].axvline(event["time_s"],lw=.8,color="#9051a1",alpha=.7)
            axes[1,0].text(event["time_s"]+.03,.04,event["event"],
                transform=axes[1,0].get_xaxis_transform(),rotation=90,fontsize=7,va="bottom")
    title=("S2 native B-spline + p/v/a tracking — real depth, no ROS; PPO pending" if native else
           "S1 sensor / viewpoint diagnostic — A* + slow follower; RACER optimizer and PPO pending")
    fig.suptitle(title,fontsize=12)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=170)
    plt.close(fig)
    print(output)


if __name__=="__main__":
    main()
