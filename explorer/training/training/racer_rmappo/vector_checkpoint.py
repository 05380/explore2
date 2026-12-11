"""Atomic learner checkpoint for independently restarted native vector segments.

Restores CPU policy/Adam/RNG. PhysX, cameras, maps and episodes must start fresh;
this never claims to resume a suspended physical world or a partial rollout.
"""
from pathlib import Path
import copy,hashlib,json,random
import numpy as np
import torch
from .candidate_ppo import save_checkpoint,load_checkpoint

VERSION='native_vector_learner_v1'


def learner_contract(cfg,task,vehicle,num_envs):
    contract=copy.deepcopy(dict(isaac_config=cfg,task_config=task,vehicle=vehicle,num_envs=num_envs,
        reset_mode='joint_on_any_episode_end'))
    contract['task_config']['candidate_ppo'].pop('total_steps',None)
    return contract


def save_vector_checkpoint(path,model,optimizer,settings,steps,region,interface,contract,learning_origin=None):
    if next(model.parameters()).device.type!='cpu':raise ValueError('v1 checkpoint contract supports a CPU learner')
    path=Path(path);temporary=path.with_suffix(path.suffix+'.partial')
    state=np.random.get_state()
    rng=dict(torch_cpu=torch.get_rng_state(),numpy_name=state[0],numpy_keys=torch.from_numpy(state[1].astype(np.int64)),
        numpy_pos=state[2],numpy_has_gauss=state[3],numpy_cached_gauss=state[4],python=random.getstate())
    save_checkpoint(temporary,model,optimizer,settings,steps,region,interface)
    checkpoint=torch.load(temporary,map_location='cpu',weights_only=True)
    checkpoint['native_vector_state']=dict(version=VERSION,contract=contract,rng=rng,
        restart_requires_fresh_episodes=True,partial_rollout_saved=False)
    if learning_origin is not None:checkpoint['learning_origin']=learning_origin
    torch.save(checkpoint,temporary);temporary.replace(path)


def restore_vector_checkpoint(path,contract,expected_schema):
    model,meta=load_checkpoint(path,'cpu',expected_schema=expected_schema)
    saved=meta.get('native_vector_state')
    if not saved or saved.get('version')!=VERSION:raise ValueError('native vector learner/RNG checkpoint required; no silent weights-only resume')
    if saved['contract']!=contract:raise ValueError('native vector checkpoint contract differs')
    settings=contract['task_config']['candidate_ppo']
    optimizer=torch.optim.Adam(model.parameters(),lr=settings['learning_rate']);optimizer.load_state_dict(meta['optimizer'])
    rng=saved['rng'];torch.set_rng_state(rng['torch_cpu'].cpu())
    np.random.set_state((rng['numpy_name'],rng['numpy_keys'].cpu().numpy().astype(np.uint32),rng['numpy_pos'],rng['numpy_has_gauss'],rng['numpy_cached_gauss']))
    random.setstate(rng['python'])
    return model,optimizer,meta


def initialize_reviewed_interface_transfer(path,contract,expected_schema,selection_path):
    """Import policy weights into a reviewed, deliberately new learner contract.

    Map/completion semantics affect observations and episode boundaries, so Adam,
    RNG and the adaptation step counter start fresh.  Source training lineage is
    retained explicitly and exact resume remains impossible across the boundary.
    """
    from .candidate_ppo import load_checkpoint,parameter_digest,candidate_components
    path=Path(path).resolve();selection_path=Path(selection_path).resolve()
    selection=json.loads(selection_path.read_text())
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if (selection.get('version')!='human_directed_working_baseline_v3' or not selection.get('selected')
            or Path(selection['checkpoint']).resolve()!=path or selection['checkpoint_sha256']!=digest
            or not selection.get('strict_completion_under_current_map_contract_demonstrated')
            or not selection.get('continuation_requires_explicit_reviewed_contract_migration')):
        raise ValueError('selected reviewed epoch-4 interface-migration evidence required')
    interface=selection.get('next_interface',{});task=contract['task_config']
    if (task.get('map',{}).get('classification',{}).get('version')!=interface.get('map_classification')
            or task.get('task_completion',{}).get('version')!=interface.get('task_completion')
            or task.get('view_retry',{}).get('version')!=interface.get('view_retry')
            or interface.get('map_and_completion_status')!='native_three_fixed_layouts_verified'
            or interface.get('view_retry_status')!='native_closed_loop_verified'
            or task['candidate_ppo']['epochs']!=selection['ppo_epochs']
            or task['planning']['decision_hz']!=selection['decision_hz']):
        raise ValueError('new learner contract differs from reviewed interface selection')
    source=torch.load(path,map_location='cpu',weights_only=True)
    saved=source.get('native_vector_state',{})
    if (saved.get('version')!=VERSION or saved.get('contract',{}).get('epoch_benchmark')!='epochs4vs6_residual_v1'
            or source.get('train_steps')!=selection['train_steps']
            or source.get('training_config',{}).get('epochs')!=selection['ppo_epochs']):
        raise ValueError('expected selected epoch-4 vector benchmark source')
    with torch.random.fork_rng(devices=[]):
        _,model_class=candidate_components(task);expected=model_class()
        model,metadata=load_checkpoint(path,'cpu',expected_schema=expected_schema)
    if model.model_config!=expected.model_config or not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError('interface transfer requires finite architecture-compatible weights')
    optimizer=torch.optim.Adam(model.parameters(),lr=task['candidate_ppo']['learning_rate'])
    origin=dict(kind='reviewed_map_completion_interface_transfer_v1',source_checkpoint=str(path),
        source_checkpoint_sha256=digest,source_train_steps=int(source['train_steps']),
        source_training_config=source['training_config'],source_learning_origin=source.get('learning_origin'),
        selection=str(selection_path),selection_sha256=hashlib.sha256(selection_path.read_bytes()).hexdigest(),
        weights_preserved=True,optimizer_restored=False,rng_restored=False,adaptation_steps_start_at_zero=True,
        fresh_episodes_required=True,old_contract_preserved_in_source=True,
        new_contract_sha256=hashlib.sha256(json.dumps(contract,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
        initial_parameter_sha256=parameter_digest(model))
    return model,optimizer,origin


def initialize_reviewed_learning_rate_fork(path,contract,expected_schema,review_path):
    """Continue an audited adaptation with only a smaller Adam learning rate.

    Policy, optimizer moments and RNG are restored from the reviewed parent.
    The explicit review gate prevents an arbitrary contract change from being
    disguised as an ordinary resume.
    """
    path=Path(path).resolve();review_path=Path(review_path).resolve()
    review=json.loads(review_path.read_text());digest=hashlib.sha256(path.read_bytes()).hexdigest()
    decision=review.get('decision',{});lineage=review.get('lineage',{})
    if (review.get('schema')!='bounded_interface_adaptation_review_v1' or not review.get('passed')
            or not decision.get('keep_checkpoint_1_as_working_baseline') or decision.get('promote_checkpoint_3')
            or Path(lineage.get('resume_checkpoint','')).resolve()!=path
            or lineage.get('resume_checkpoint_sha256')!=digest):
        raise ValueError('reviewed rejected-adaptation evidence required for learning-rate fork')
    source=torch.load(path,map_location='cpu',weights_only=True);saved=source.get('native_vector_state',{})
    if saved.get('version')!=VERSION:raise ValueError('native vector learner parent required')
    previous=saved['contract'];prior=previous['task_config']['candidate_ppo']['learning_rate']
    target=contract['task_config']['candidate_ppo']['learning_rate']
    def comparable(value):
        result=copy.deepcopy(value);result['task_config']['candidate_ppo'].pop('learning_rate',None);return result
    if comparable(previous)!=comparable(contract) or not (0 < target < prior):
        raise ValueError('learning-rate fork must preserve the contract and strictly reduce learning rate')
    model,optimizer,metadata=restore_vector_checkpoint(path,previous,expected_schema)
    for group in optimizer.param_groups:group['lr']=target
    origin=copy.deepcopy(metadata.get('learning_origin'))
    if not isinstance(origin,dict) or origin.get('kind')!='reviewed_map_completion_interface_transfer_v1':
        raise ValueError('learning-rate fork requires reviewed interface-transfer lineage')
    record=dict(kind='reviewed_learning_rate_fork_v1',parent_checkpoint=str(path),parent_checkpoint_sha256=digest,
        parent_train_steps=int(metadata['train_steps']),review=str(review_path),
        review_sha256=hashlib.sha256(review_path.read_bytes()).hexdigest(),previous_learning_rate=float(prior),
        new_learning_rate=float(target),optimizer_state_restored=True,rng_restored=True,fresh_episodes_required=True)
    origin.setdefault('adaptation_schedule_forks',[]).append(record)
    return model,optimizer,metadata,origin,record


def initialize_reviewed_distribution_transfer(path,contract,expected_schema,selection_path):
    """Transfer reviewed weights into declared diverse worlds and tasks.

    Scene/task distribution changes start a new adaptation counter and Adam
    state.  Policy architecture, sensing, mapping, rewards, dynamics and PPO
    settings must remain exact.  This prevents scene diversity from hiding an
    unrelated algorithm change.
    """
    from .candidate_ppo import candidate_components,load_checkpoint,parameter_digest
    from .vector_training_distribution import VERSION as DISTRIBUTION_VERSION
    path=Path(path).resolve();selection_path=Path(selection_path).resolve()
    selection=json.loads(selection_path.read_text());digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if (selection.get('schema')!='current_exploration_working_checkpoint_v1' or not selection.get('selected')
            or Path(selection.get('checkpoint','')).resolve()!=path
            or selection.get('checkpoint_sha256')!=digest
            or selection.get('ppo_epochs')!=4 or selection.get('decision_hz')!=1.
            or selection.get('strict_fixed_layout_completions',0)<3):
        raise ValueError('selected current working checkpoint evidence required')
    source=torch.load(path,map_location='cpu',weights_only=True);saved=source.get('native_vector_state',{})
    if saved.get('version')!=VERSION:raise ValueError('native vector learner parent required')
    previous=saved['contract'];distribution=contract.get('environment_distribution')
    if (not isinstance(distribution,dict) or distribution.get('version')!=DISTRIBUTION_VERSION
            or not distribution.get('passed') or distribution.get('num_envs')!=contract.get('num_envs')
            or not distribution.get('policy_inputs_exclude_scene_truth') or not distribution.get('reward_unchanged')):
        raise ValueError('audited diverse-world contract required')
    old_regions=previous['task_config']['region_tasks'];new_regions=contract['task_config']['region_tasks']
    if (old_regions['grid_shape']!=new_regions['grid_shape'] or old_regions['reward']!=new_regions['reward']
            or old_regions['evaluation_region']!=new_regions['evaluation_region']
            or any(new_regions['regions'].get(name)!=value for name,value in old_regions['regions'].items())
            or new_regions['training_region_cycle']!=distribution['declared']['region_cycle']):
        raise ValueError('distribution transfer may only add declared equal-size responsibilities')
    def comparable(value,old=False):
        value=copy.deepcopy(value);value.pop('environment_distribution',None)
        task=value['task_config'];task.pop('vector_training_distribution',None)
        task['region_tasks']=copy.deepcopy(old_regions)
        scene=value['isaac_config']['scene']
        if old:
            reference=copy.deepcopy(scene['obstacles'])
        else:
            worlds=scene.pop('world_obstacles',None)
            if not isinstance(worlds,list) or not worlds or worlds[0]!=previous['isaac_config']['scene']['obstacles']:
                raise ValueError('first diverse layout must preserve the reviewed parent layout')
            reference=copy.deepcopy(worlds[0])
        scene['obstacles']=reference
        return value
    if comparable(previous,old=True)!=comparable(contract):
        raise ValueError('distribution transfer must preserve policy, reward, sensing, dynamics and optimizer settings')
    with torch.random.fork_rng(devices=[]):
        _,model_class=candidate_components(contract['task_config']);expected=model_class()
        model,metadata=load_checkpoint(path,'cpu',expected_schema=expected_schema)
    if model.model_config!=expected.model_config or not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError('distribution transfer requires finite architecture-compatible weights')
    optimizer=torch.optim.Adam(model.parameters(),lr=contract['task_config']['candidate_ppo']['learning_rate'])
    origin=dict(kind='reviewed_training_distribution_transfer_v1',source_checkpoint=str(path),
        source_checkpoint_sha256=digest,source_train_steps=int(source['train_steps']),
        source_learning_origin=source.get('learning_origin'),selection=str(selection_path),
        selection_sha256=hashlib.sha256(selection_path.read_bytes()).hexdigest(),weights_preserved=True,
        optimizer_restored=False,rng_restored=False,adaptation_steps_start_at_zero=True,
        fresh_episodes_required=True,environment_distribution=copy.deepcopy(distribution),
        new_contract_sha256=hashlib.sha256(json.dumps(contract,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
        initial_parameter_sha256=parameter_digest(model))
    return model,optimizer,origin


def initialize_scaling_benchmark(path,contract,expected_schema):
    """Fork a bounded benchmark with identical learner/Adam/RNG, fresh worlds.

    Only world count and collection length may differ from the parent. The
    benchmark marker deliberately makes these checkpoints incompatible with
    ordinary training resume; the caller starts a separate step counter at 0.
    """
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    saved=checkpoint.get('native_vector_state',{})
    if saved.get('version')!=VERSION:raise ValueError('native benchmark parent required')
    previous=saved['contract']
    if previous.get('scaling_benchmark') or previous.get('epoch_benchmark'):raise ValueError('benchmark parent must be a production checkpoint')
    if contract.get('scaling_benchmark')!='world_count_v1':raise ValueError('explicit scaling benchmark marker required')
    def comparable(value):
        value=copy.deepcopy(value);value.pop('num_envs');value.pop('scaling_benchmark',None)
        value['task_config']['candidate_ppo'].pop('rollout_steps',None)
        return value
    if comparable(previous)!=comparable(contract):
        raise ValueError('scaling benchmark must preserve scene, task, safety and optimizer settings')
    return restore_vector_checkpoint(path,previous,expected_schema)


def initialize_epoch_benchmark(path,contract,expected_schema):
    """Explicit residual-interface fork; only epochs 4/6 differ between arms.

    Preserve learner, Adam, RNG and parent step lineage. No silent production
    resume: the benchmark marker and new interface remain in child contracts.
    """
    from .residual_views import DEFAULT_CONFIG
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    saved=checkpoint.get('native_vector_state',{})
    if saved.get('version')!=VERSION:raise ValueError('native benchmark parent required')
    previous=saved['contract']
    if any(k in previous for k in ('scaling_benchmark','epoch_benchmark','diagnostic_fault_injection')):
        raise ValueError('epoch comparison requires a production parent')
    if (contract.get('epoch_benchmark')!='epochs4vs6_residual_v1' or
            contract['task_config'].get('residual_views')!=DEFAULT_CONFIG or
            contract['task_config']['candidate_ppo']['epochs'] not in (4,6)):
        raise ValueError('explicit residual epoch benchmark contract required')
    def comparable(value):
        result=copy.deepcopy(value);result.pop('epoch_benchmark',None)
        result['task_config'].pop('residual_views',None)
        result['task_config']['candidate_ppo'].pop('epochs',None)
        return result
    if 'residual_views' in previous['task_config'] or comparable(previous)!=comparable(contract):
        raise ValueError('epoch benchmark must preserve all settings except residual proposals and epochs')
    return restore_vector_checkpoint(path,previous,expected_schema)
