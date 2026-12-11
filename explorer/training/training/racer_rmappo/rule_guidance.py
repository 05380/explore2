"""Optional training labels from current policy-visible candidates and outcomes.

The teacher never executes an action, changes a mask, or contributes reward.
Only decisions with multiple available poses and no committed goal are taught.
"""
import math
import numpy as np
import torch


def guidance_coefficient(settings, completed_steps):
    options=settings.get('rule_guidance')
    if options is None:return 0.
    if set(options)!={'version','initial_coefficient','decay_steps','max_choice_kl'} or options['version']!='measured_feedback_v1':
        raise ValueError('unsupported rule guidance contract')
    coefficient=float(options['initial_coefficient']);decay=options['decay_steps']
    if not math.isfinite(coefficient) or coefficient<=0 or type(decay) is not int or decay<1:
        raise ValueError('invalid rule guidance schedule')
    limit=float(options['max_choice_kl'])
    if not math.isfinite(limit) or limit<=0:raise ValueError('invalid guidance KL budget')
    if type(completed_steps) is not int or completed_steps<0:raise ValueError('invalid guidance step counter')
    return coefficient*max(0.,1.-completed_steps/decay)


def teacher_targets(observations):
    from .region_benchmark import select_region_feedback_rule
    targets=np.full(len(observations),-1,dtype=np.int64)
    for i,observation in enumerate(observations):
        mask=observation.tensors['action_mask']
        if mask[-2] or np.count_nonzero(mask[:-2])<2:continue
        action,_=select_region_feedback_rule(observation)
        if not 0<=action<len(mask)-2 or not mask[action]:raise ValueError('teacher suggested invalid pose')
        targets[i]=action
    return targets


def guidance_nll(distribution,targets,action_mask):
    targets=torch.as_tensor(targets,device=distribution.probs.device,dtype=torch.long)
    masks=action_mask.to(device=targets.device,dtype=torch.bool)
    if targets.shape!=masks.shape[:1] or torch.any(targets < -1) or torch.any(targets >= masks.shape[1]-2):
        raise ValueError('guidance labels must be pose indices or -1')
    selected=targets>=0
    if selected.any():
        rows=torch.nonzero(selected,as_tuple=True)[0]
        if not masks[rows,targets[selected]].all() or masks[rows,-2].any() or (masks[rows,:-2].sum(1)<2).any():
            raise ValueError('guidance cannot teach masked, committed or forced actions')
        return -distribution.log_prob(targets.clamp_min(0))[selected].mean()
    return distribution.probs.sum()*0.
