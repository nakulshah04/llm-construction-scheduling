import copy
import unittest
from src.generation.ghent import normalize_record
from src.generation.schema import validate_schedule
from src.evaluation.temporal import earliest_schedule
from src.evaluation.metrics import evaluate


def schedule(kind='FS', lag=0):
    return {'project_id':'p','activities':[
        {'id':'a','name':'A','duration_days':4,'resources':[{'name':'worker','qty':2}]},
        {'id':'b','name':'B','duration_days':2,'resources':None}],
        'dependencies':[{'predecessor':'a','successor':'b','type':kind,'lag_days':lag}]}


class ReadinessTests(unittest.TestCase):
    def test_exact_duplicates_and_blank_names_are_audited_without_mutation(self):
        record={'record_type':'reference_schedule','data':{
            'activities':[{'id':'a','name':''},{'id':'a','name':''}],
            'relations':[{'pred':'a','succ':'a','type':'SS','lag_days':0}]*2}}
        original=copy.deepcopy(record)
        fixed,changes=normalize_record(record)
        self.assertEqual(record,original)
        self.assertEqual(len(changes),3)
        self.assertEqual(fixed['data']['activities'],[{'id':'a','name':'[Unnamed activity a]'}])

    def test_conflicting_duplicates_fail(self):
        record={'record_type':'reference_schedule','data':{'activities':[],
            'relations':[{'pred':'a','succ':'b','type':'FS','lag_days':v} for v in [0,1]]}}
        with self.assertRaisesRegex(ValueError,'Conflicting'): normalize_record(record)

    def test_all_generalized_relations_and_leads(self):
        for kind, start in [('FS',5),('SS',1),('FF',3),('SF',0)]:
            self.assertEqual(earliest_schedule(schedule(kind,1))['earliest_start_days']['b'],start)
        self.assertEqual(earliest_schedule(schedule('FS',-2))['makespan_days'],4)
        self.assertEqual(earliest_schedule(schedule())['critical_activity_ids'],['a','b'])

    def test_cycles_and_unknown_duration(self):
        s=schedule(); s['dependencies'].append({'predecessor':'b','successor':'a','type':'FS','lag_days':0})
        self.assertEqual(earliest_schedule(s)['status'],'infeasible_positive_cycle')
        s['activities'][0]['duration_days']=None
        self.assertIsNone(earliest_schedule(s)['makespan_days'])

    def test_quantities_and_missing_coverage(self):
        ref=schedule(); pred=copy.deepcopy(ref)
        pred['activities'][0]['resources'][0]['qty']=5
        m=evaluate(pred,ref)
        self.assertEqual(m['resource_quantity_mae'],3)
        self.assertEqual(m['resource_exact_set_accuracy'],1)
        pred['activities'][0]['resources'][0]['qty']=None
        m=evaluate(pred,ref)
        self.assertIsNone(m['resource_quantity_mae'])
        self.assertEqual(m['resource_quantity_coverage'],0)
        pred['activities'][0]['resources'][0]['qty']=-1
        with self.assertRaises(ValueError): validate_schedule(pred)

    def test_fixed_id_edits_and_lag_error(self):
        ref=schedule(); pred=schedule(lag=2)
        m=evaluate(pred,ref)
        self.assertEqual(m['lag_mae_days'],2)
        self.assertEqual(m['fixed_id_node_edge_edit_count'],0)
        self.assertEqual(m['precedence_timing']['makespan_absolute_error_days'],2)
