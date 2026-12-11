"""Reserve the same conservative launch square in generation and USD audit."""
from pathlib import Path
import yaml
from racer_rmappo.planned_scene_layout import circle_rect_gap,validate_layout


def test_tree_near_launch_corner_uses_full_rendered_aabb():
    cfg=yaml.safe_load((Path(__file__).resolve().parents[2]/'configs/planned_site_preview.yaml').read_text())
    cfg.update(buildings=0,trees=1,walls=0,road_y_m=[])
    tree=dict(x=6.,y=6.,radius=1.2)
    # A circular crown misses the corner, but its conservative rendered box
    # overlaps the launch square. The generation-side validator must reject.
    assert circle_rect_gap(6.,6.,1.2,(0.,0.,10.,10.))>0
    layout=dict(buildings=[],walls=[],trees=[tree])
    audit=validate_layout(cfg,layout)
    assert not audit['passed'] and not audit['checks']['launch_clear']
    assert all(v for k,v in audit['checks'].items() if k!='launch_clear')
    tree.update(x=7.,y=7.)
    assert validate_layout(cfg,layout)['passed']
