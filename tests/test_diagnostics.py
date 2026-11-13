import copy
import unittest

from src.evaluation.diagnostics import diagnose
from src.evaluation.metrics import evaluate


def schedule(edges, durations=(1, 2, 3, None)):
    return {'project_id': 'p', 'activities': [
        dict(id=k, name=k, duration_days=d, resources=[])
        for k, d in zip('abcd', durations)], 'dependencies': [
        dict(predecessor=a, successor=b, type=t, lag_days=0) for a, b, t in edges]}


class DiagnosticTests(unittest.TestCase):
    def test_explains_edges_without_changing_predictions_or_scores(self):
        ref=schedule([('a','b','FS'),('b','c','SS'),('c','d','FS')], (4,2,3,5))
        pred=schedule([('a','c','FS'),('b','c','FS'),('d','c','FS')])
        visible={'project_id':'p','activities':[dict(id=k,name=k) for k in 'abcd'], 'resource_pool':[]}
        before=copy.deepcopy(pred)
        scores=evaluate(pred,ref)
        result=diagnose(pred,visible,ref)
        self.assertEqual(result['extra_edge_categories'], {
            'reference_path_but_not_direct_edge':1,'wrong_relation_type':1,'reversed_reference_pair':1})
        self.assertEqual(result['duration_errors'][0]['signed_error_days'],-3)
        self.assertEqual(result['missing_duration_ids'],['d'])
        self.assertEqual(result['empty_resources_with_missing_catalogue'],list('abcd'))
        self.assertEqual(result['untyped_direct_edges']['matched_count'],1)
        self.assertEqual(pred,before)
        self.assertEqual(evaluate(pred,ref),scores)

    def test_null_resource_unknown_and_duplicates_are_distinguished(self):
        pred=schedule([])
        pred['activities'][0]['resources']=None
        visible={'project_id':'p','activities':[dict(id=k,name='Repeated' if k in 'ab' else k,wbs='g') for k in 'abcd']}
        result=diagnose(pred,visible)
        self.assertEqual(result['duplicate_input_names_same_wbs'],[['a','b']])
        self.assertEqual(result['empty_resources_with_missing_catalogue'],list('bcd'))
        self.assertEqual(result['isolated_activity_ids'],list('abcd'))
        self.assertNotIn('duration_errors',result)
