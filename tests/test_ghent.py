import copy
import json
import unittest
from src.generation.baseline import prepare_messages
from src.generation.schema import project_input
from src.generation.ghent import reference_record


class GhentTests(unittest.TestCase):
    def sample(self):
        return {'template':'collected-input/2','record_type':'project_input',
            'access':'model_input','dataset':'ghent_dslib','split':'train','project_id':'p',
            'data':{'activities':[{'id':'a','name':'Build','group':'g','duration_days':999}],
                    'wbs_groups':[{'id':'g','name':'Structure','parent':None}],
                    'calendar':{'hours_per_day':8},'project_context':{
                        'scope_summary':'Two buildings','storeys_by_building':[5,4],
                        'physical_extent':[{'value':1,'unit':'km','scope':'road','answer':'SECRET'}]},
                    'relations':[{'answer':'SECRET'}]}}

    def test_projection_and_prompt_preserve_context_without_answers(self):
        raw=self.sample(); before=copy.deepcopy(raw)
        visible=project_input(raw)
        prompt=json.loads(prepare_messages(raw)[1]['content'])
        self.assertEqual(prompt,visible)
        self.assertEqual(prompt['activities'][0]['wbs'],'g')
        self.assertEqual(prompt['project_context']['storeys_by_building'],[5,4])
        self.assertNotIn('SECRET',json.dumps(prompt))
        self.assertNotIn('duration_days',json.dumps(prompt))
        self.assertEqual(raw,before)

    def test_masked_input_and_reference_rejection(self):
        raw=self.sample(); raw['access']='model_input_masked'
        self.assertEqual(project_input(raw)['project_id'],'p')
        raw['access']='scoring_only'
        with self.assertRaises(ValueError): project_input(raw)

    def test_reference_projection_preserves_unknown_and_zero(self):
        raw={'record_type':'reference_schedule','access':'scoring_only','dataset':'ghent_dslib',
             'project_id':'p','data':{'activities':[{'id':'a','name':'Build','duration_days':0,
                 'resources':[{'name':'Worker','qty':2}]}],'relations':[]}}
        result=reference_record(raw)
        self.assertEqual(result['activities'][0]['duration_days'],0)
        self.assertEqual(result['activities'][0]['resources'],[{'name':'Worker','qty':2}])
        raw['data']['activities'][0]['duration_days']=None
        self.assertIsNone(reference_record(raw)['activities'][0]['duration_days'])

    def test_duplicate_ids_are_explicit_failures(self):
        raw=self.sample(); raw['data']['activities'].append({'id':'a','name':'Different'})
        with self.assertRaisesRegex(ValueError,'Conflicting'): project_input(raw)
