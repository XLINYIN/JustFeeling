import json
import sys
import unittest
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'weighing'))
from powder_catalog import load_catalog
from environment.contact_pair_friction import resolve_contact_pair_friction
from environment.action_protocol import decode_powder_action
from experiment_config import load_experiment_config, training_protocol
from perception_adapter import EpisodeLatentProvider
from perception.feature_normalization import normalize_endpoint
from ratio_observation import RatioObservationBuilder

class IntegrationTests(unittest.TestCase):
    def test_all_powders_preserve_effective_materials_and_shape(self):
        cfg=load_experiment_config(ROOT/'configs/latent_observation.json')
        rows=[json.loads(l) for l in Path(cfg['catalog']).read_text(encoding='utf8').splitlines()]
        catalog=load_catalog(cfg['catalog'],min_aor_deg=25,max_aor_deg=45)
        self.assertEqual(len(catalog),2000)
        for raw,row in zip(rows,catalog):
            overrides=row.to_env_overrides()
            for key,val in raw['parameter_overrides'].items():self.assertEqual(overrides[key],val)
            material=resolve_contact_pair_friction(overrides)
            self.assertAlmostEqual(material['particle_material']['static_friction']*material['spoon_material']['static_friction'],overrides['contact_surface_static_friction'])
        protocol=training_protocol(cfg)
        self.assertEqual(protocol['action']['shake_distance_mm'],[2.,12.])
        self.assertEqual(protocol['action']['speed_factor'],[.1,.2])
        self.assertEqual(protocol['action']['incline_degrees'],[0.,20.])
        self.assertEqual(protocol['termination']['max_actions'],5)
        self.assertEqual(protocol['physics']['stage_settle_s'],.5)

    def test_frozen_latent_and_unchanged_perception_normalization(self):
        torch.set_num_threads(4)
        cfg=load_experiment_config(ROOT/'configs/latent_observation.json')
        provider=EpisodeLatentProvider(cfg['probe_records'],cfg['perception_checkpoint'])
        for key in list(provider.records)[::499]:
            result=provider.for_powder(key)
            self.assertEqual(result.z.shape,(16,));self.assertTrue(np.isfinite(result.z).all())
            self.assertIs(result,provider.for_powder(key))
        self.assertFalse(any(p.requires_grad for p in provider.encoder.parameters()))
        for amplitude in [2.,8.,16.]:
            feature=normalize_endpoint(15.,amplitude,.15,.5)
            np.testing.assert_allclose(feature,[.5,(amplitude-2.)/14.,1./3.,.5],atol=1e-7)

    def test_weighing_normalization_is_independent_of_frozen_perception(self):
        for value,amplitude,speed,incline in [(0.,2.,.1,0.),(.5,7.,.15,10.),(1.,12.,.2,20.)]:
            action=decode_powder_action([value,value,value])
            self.assertAlmostEqual(action.shake_distance_m*1000,amplitude)
            self.assertAlmostEqual(action.shake_speed_factor,speed)
            self.assertAlmostEqual(action.shake_incline_degrees,incline)

    def test_old_model_rejected(self):
        old=ROOT.parent/'outputs/feeling_dual_full_20261101/model/feeling_dual_best.pt'
        if not old.exists():self.skipTest('legacy fixture not shipped')
        with self.assertRaises(ValueError):EpisodeLatentProvider(ROOT/'data/0p3mm/feeling6_records.jsonl',old)
