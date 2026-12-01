import unittest
from incident_evaluation import forecast_incidents


class IncidentTests(unittest.TestCase):
    def test_telemetry_warnings_use_real_availability(self):
        from incident_evaluation import warning_incidents
        records=[dict(issued_at=5,available_at_s=6,alarm=True),
                 dict(issued_at=9,available_at_s=10,alarm=True)]
        q=warning_incidents(self.rows(),records)
        self.assertEqual(q['detected'],1)
        self.assertEqual(q['events'][0]['lead_s'],4)
        self.assertEqual(warning_incidents(self.rows(),records[1:])['unavailable'],1)

    def rows(self):
        return [[t,10 if 10<=t<15 else 100,100]+[None]*15 for t in range(-127,31)]

    def forecast(self,origin,values,available=None):
        return dict(issued_at=origin,values=values,available_at_s=origin if available is None else available)

    def test_earlier_warning_counts_even_if_latest_forecast_misses(self):
        q=forecast_incidents(self.rows(),[self.forecast(5,[10]*5),self.forecast(9,[100]*5)])
        self.assertEqual(q['detected'],1)
        self.assertEqual(q['events'][0]['lead_s'],5)

    def test_late_and_ongoing_are_not_advance_predictions(self):
        q=forecast_incidents(self.rows(),[self.forecast(9,[10]*5,10),self.forecast(11,[10]*5)])
        self.assertEqual(q['detected'],0)
        self.assertEqual(q['unavailable'],1)

    def test_missed_and_false_episodes(self):
        q=forecast_incidents(self.rows(),[self.forecast(1,[10]*5),self.forecast(2,[10]*5),self.forecast(9,[100]*5)])
        self.assertEqual(q['missed'],1)
        self.assertEqual(q['false_alarms'],[dict(start_s=1,end_s=2)])

    def test_right_edge_and_one_second_drop(self):
        rows=self.rows();rows[-1][1]=0
        q=forecast_incidents(rows,[self.forecast(29,[10]*5)])
        self.assertEqual(len(q['events']),1)
        self.assertEqual(q['pending'],1)
        self.assertEqual(q['false_alarms'],[])
