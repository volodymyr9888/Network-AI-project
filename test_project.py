import json
from pathlib import Path
import tempfile
import unittest
from benchmark import windows
from dashboard import Replay
from model_adapters import Predictor


class ProjectTests(unittest.TestCase):
    def test_live_launcher_defaults_to_telemetry_and_can_disable_it(self):
        import runpy
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            Path(directory,'forest.json').write_text('{}')
            for option in ([],['--warning','none']):
                argv=['lab_live.py','--model','persistence','--artifacts',directory]+option
                with patch('sys.argv',argv), patch('subprocess.call',return_value=0) as launch:
                    with self.assertRaises(SystemExit) as stopped:
                        runpy.run_path(str(Path(__file__).with_name('lab_live.py')),run_name='__main__')
                    self.assertEqual(stopped.exception.code,0)
                env=launch.call_args.kwargs['env']
                self.assertEqual(env['NETWORK_AI_WARNING_KIND'],'none' if option else 'forest')
                self.assertEqual('NETWORK_AI_WARNING_MODEL' in env,not bool(option))

    def test_restore_keeps_only_original_forecasts(self):
        with tempfile.TemporaryDirectory() as directory:
            replay=Replay(Path(directory)/'missing.csv',live=True)
            rows=[[t,100,100]+[None]*15 for t in range(-127,181)]
            original=[dict(issued_at=0,values=[100]*5,available_at_s=0,baseline=100,latency_ms=1)]
            replay.restore_finished(dict(prepared_measurements=rows[:128],measurements=rows[128:],
                run_id='123',forecasts=original,model_metadata={'model':'chronos'}))
            self.assertEqual(replay.count,180)
            self.assertEqual(replay.forecasts,original)
            self.assertIsNone(replay.error)
            self.assertIsNotNone(replay.telemetry_warning)

    def test_bolt_target_only_contract(self):
        import torch
        class Model:
            def predict_quantiles(self, context, prediction_length, quantile_levels):
                self.context = context
                self.options = prediction_length, quantile_levels
                return torch.arange(5, dtype=torch.float32).reshape(1,5,1), None
        p=Predictor.__new__(Predictor)
        p.name='bolt-small'; p.device='cpu'; p.use_covariates=False; p.model=Model()
        self.assertEqual(p(list(range(128)), [[999]*128]), list(range(5)))
        self.assertEqual(tuple(p.model.context.shape), (1,128))
        self.assertEqual(p.model.options, (5,[.5]))

    def test_t5_sampling_is_repeatable_and_preserves_rng(self):
        import torch
        class Model:
            def predict_quantiles(self, context, prediction_length, quantile_levels, num_samples):
                self.options = tuple(context.shape), prediction_length, quantile_levels, num_samples
                return torch.rand(1,5,1), None
        p=Predictor.__new__(Predictor)
        p.name='t5-large'; p.device='cpu'; p.use_covariates=False; p.model=Model()
        before=torch.random.get_rng_state().clone()
        first=p(list(range(128)), [[999]*128])
        self.assertEqual(first,p(list(range(128))))
        self.assertTrue(torch.equal(before,torch.random.get_rng_state()))
        self.assertEqual(p.model.options,((1,128),5,[.5],20))

    def test_windows_never_use_future(self):
        rows = [[i, i * 10, i * 20] for i in range(1, 141)]
        state = dict(measurements=rows)
        tasks = list(windows(state))
        self.assertEqual(len(tasks), 8)
        origin, context, features = tasks[0]
        self.assertEqual(origin, 128)
        self.assertEqual(context[-1], 1280)
        self.assertEqual(features[0][-1], 2560)
        state['measurements'][-1][0] += 1
        with self.assertRaises(ValueError):
            list(windows(state))

    def test_persistence_contract(self):
        p = Predictor('persistence')
        self.assertEqual(p(list(range(128))), [127] * 5)
        self.assertFalse(p.use_covariates)
        with self.assertRaises(ValueError):
            p([1, 2])

    def test_control_run_isolation_and_cause(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'telemetry.csv'
            replay = Replay(path, live=True, scenario='VariableRadio')
            replay.run_id = 123456789123456789
            request = dict(run_id=str(replay.run_id), mode='manual', load=.75,
                           duration=10, cause='transmitter_power_drop')
            replay.set_interference(request)
            self.assertEqual(Path(str(path)+'.control').read_text().split(),
                [str(replay.run_id), '1', '1', '0.75', '10', '1'])
            for key, value in [('run_id','old'), ('cause','bad'), ('load',float('nan')), ('duration',0)]:
                with self.assertRaises(ValueError):
                    replay.set_interference(dict(request, **{key:value}))
            replay.count = 180
            with self.assertRaises(ValueError):
                replay.set_interference(request)

    def test_event_cause_and_late_forecast(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'telemetry.csv'
            replay = Replay(path, live=True, scenario='VariableRadio')
            Path(str(path)+'.events.csv').write_text('9,0,baseline,0.05,0\n9,1,manual,0.05,1,transmitter_power_drop,1\n8,2,manual,1,99\n')
            forecasts = [dict(issued_at=0, available_at_s=1, values=[100, 10, 10, 10, 10]),
                         dict(issued_at=1, available_at_s=2, values=[0]*5)]
            replay.prepared_measurements = [[0, 100, 100]]
            phases, events = replay.interference_events(9, 3, forecasts, [[1,100,100],[2,10,100],[3,100,100]])
            self.assertEqual(len(phases), 2)
            self.assertEqual(events[0]['cause'], 'transmitter_power_drop')
            self.assertEqual(events[0]['predicted_bps'], 10)
            self.assertEqual(events[0]['lead_s'], 1)
            self.assertEqual(events[0]['end_s'], 3)
            self.assertTrue(events[0]['warned'])
            _, events = replay.interference_events(9, 3,
                [dict(issued_at=1, available_at_s=1, values=[60]*5)],
                [[1,100,100],[2,60,1000],[3,1000,1000]])
            self.assertFalse(events[0]['warned'])  # Do not use future demand to fabricate advance warning.


if __name__ == '__main__':
    unittest.main()
