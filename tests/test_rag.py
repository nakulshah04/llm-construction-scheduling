"""Configuration (b) retrieval and prompt tests; fakes stand in for the neural models."""
import json
import math
import tempfile
import unittest
from pathlib import Path

from src.generation import rag
from src.generation.baseline import PROMPTS, prepare_messages
from src.retrieval import corpus, evidence, metrics
from src.retrieval.hybrid import HybridRetriever, rrf
from src.retrieval.lexical import BM25, tokenize


class FakeEmbedder:
    """Bag-of-words unit vectors; deterministic and dependency-free."""
    def encode(self, texts, query=False):
        vectors = []
        for text in texts:
            counts = {}
            for token in tokenize(text):
                counts[token] = counts.get(token, 0) + 1
            norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
            vectors.append({k: v / norm for k, v in counts.items()})
        return vectors

    def top(self, queries, passages, k):
        rows = []
        for q in queries:
            scores = [(sum(q.get(t, 0) * w for t, w in p.items()), i) for i, p in enumerate(passages)]
            rows.append([i for s, i in sorted(scores, key=lambda x: (-x[0], x[1]))[:k]])
        return rows


class FakeReranker:
    def score(self, pairs):
        return [len(set(tokenize(q)) & set(tokenize(p))) for q, p in pairs]


def manual(chunk_id, text, words=None):
    return dict(access='retrieval_corpus', split=None, data=dict(chunk_id=chunk_id, kind='manual', title='Manual',
                section='Ch 1', n_words=words if words is not None else len(text.split()), project_id=None, text=text))


def history(chunk_id, project, text, split='train'):
    return dict(access='retrieval_corpus', split=split, data=dict(chunk_id=chunk_id, kind='historical_schedule',
                project_id=project, subtype='residential', text=text))


def write_root(root, manuals, histories, train=('ghent_C1',), validation=('ghent_V1',), test=('ghent_T1',)):
    (root / 'retrieval').mkdir(parents=True)
    (root / 'splits.json').write_text(json.dumps(dict(splits=dict(train=list(train), validation=list(validation),
                                                                  test=list(test)), files=[])), encoding='utf-8')
    for name, rows in (('manuals_chunks.jsonl', manuals), ('history_chunks_train.jsonl', histories)):
        (root / 'retrieval' / name).write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')


LONG = ' '.join(f'word{i}' for i in range(600))
FILLER = ' '.join(['general text about planning'] * 10)


class CorpusTests(unittest.TestCase):
    def test_windows_cover_text_within_size(self):
        windows = corpus.split_text(LONG, size=200, overlap=40)
        self.assertTrue(all(len(w) <= 200 for w in windows))
        joined = ' '.join(windows)
        self.assertTrue(all(f'word{i}' in joined.split() for i in range(600)))
        self.assertEqual(corpus.split_text('short text'), ['short text'])

    def test_history_windows_keep_header_and_every_line(self):
        lines = [f'- Activity {i} | 2 d | after: start' for i in range(80)]
        text = 'Project scope: a house.\nHistorical schedule, 80 activities.\n' + '\n'.join(lines)
        windows = corpus.split_history(text, size=300)
        self.assertGreater(len(windows), 1)
        self.assertTrue(all(w.startswith('Project scope: a house.\nHistorical schedule') for w in windows))
        body = [l for w in windows for l in w.splitlines() if l.startswith('- ')]
        self.assertEqual(body, lines)

    def test_load_corpus_filters_and_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_root(root, [manual('m1', FILLER + ' concrete pour'), manual('m2', 'OCTOBER 1996', words=2)],
                       [history('hist_C1_000', 'ghent_C1', 'Project scope: x.\n- Pour | 1 d | after: start')])
            passages, prov = corpus.load_corpus(root)
            self.assertEqual({p['chunk_id'] for p in passages}, {'m1', 'hist_C1_000'})
            self.assertEqual(prov['manual_chunks_dropped_under_min_words'], 1)
            self.assertEqual(set(prov['files']), set(corpus.CORPUS_FILES))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_root(root, [], [history('hist_V1_000', 'ghent_V1', '- Pour | 1 d | after: start', split='train')])
            with self.assertRaises(ValueError):
                corpus.load_corpus(root)   # a validation project's schedule must never be retrievable


class RetrievalTests(unittest.TestCase):
    def test_bm25_and_rrf(self):
        index = BM25(['pour concrete slab', 'paint walls', 'install roof tiles'])
        self.assertEqual(index.top('concrete pour', 2)[0], 0)
        self.assertEqual(rrf([[1, 2, 3], [3, 1]]), [1, 3, 2])

    def test_hybrid_excludes_disallowed_passages(self):
        passages = [dict(passage_id='a#0', chunk_id='a', project_id='ghent_C1', text='pour concrete slab', label='x'),
                    dict(passage_id='b#0', chunk_id='b', project_id=None, text='concrete slab curing', label='y')]
        retriever = HybridRetriever(passages, FakeEmbedder(), FakeReranker())
        hits = retriever.search(['pour concrete slab'], allowed=lambda p: p['project_id'] != 'ghent_C1')
        self.assertEqual([passages[i]['passage_id'] for i, _ in hits[0]], ['b#0'])


def chars(text):
    return len(text) // 4 + 1


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.passages = [dict(passage_id=f'c{n}#{w}', chunk_id=f'c{n}', kind='manual', project_id=None,
                              label=f'Manual {n}', text=f'topic{n} ' + 'text ' * 40) for n in range(6) for w in range(3)]
        self.visible = dict(project_id='ghent_V1', wbs_groups=[dict(id='G1', name='Concrete'), dict(id='G2', name='Roof')],
                            activities=[dict(id='A1', name='Pour', wbs='G1'), dict(id='A2', name='Cure', wbs='G1'),
                                        dict(id='A3', name='Tiles', wbs='G2')])

    def test_queries_name_their_work_package(self):
        self.assertEqual(evidence.activity_queries(self.visible)[0], ('A1', 'G1', 'Pour. Work package: Concrete.'))

    def test_select_spreads_over_groups_and_respects_limits(self):
        # Concrete activities favour chunk 0 windows; the roof activity favours chunk 5.
        results = [[(0, 9), (1, 8), (2, 7), (3, 6)], [(1, 9), (0, 8), (2, 7)], [(15, 9), (16, 8), (17, 7)]]
        chosen = evidence.select(self.visible, results, self.passages, chars, budget=10000)
        ids = [p['passage_id'] for p in chosen['passages']]
        # Round robin, largest group first; a third window of c0 or c5 is refused.
        self.assertEqual(ids, ['c0#0', 'c5#0', 'c0#1', 'c5#1', 'c1#0'])
        self.assertLessEqual(sum(1 for p in chosen['passages'] if p['chunk_id'] == 'c0'), evidence.MAX_WINDOWS_PER_CHUNK)
        self.assertEqual([p['evidence_id'] for p in chosen['passages']], [f'E{n}' for n in range(1, len(ids) + 1)])
        small = evidence.select(self.visible, results, self.passages, chars, budget=80)
        self.assertLessEqual(small['used_tokens'], 80)
        self.assertLess(len(small['passages']), len(ids))

    def test_render_block(self):
        self.assertEqual(evidence.render_block([]), '')
        block = evidence.render_block([dict(label='L', text='T')])
        self.assertTrue(block.startswith(evidence.HEADER) and block.endswith('[E1] L\nT'))


class PromptTests(unittest.TestCase):
    def project(self):
        return dict(project_id='ghent_X', activities=[dict(id='A1', name='Pour')])

    def test_user_message_extends_configuration_a_exactly(self):
        a = prepare_messages(self.project(), 'v3')
        b = rag.build_messages(self.project(), [dict(label='L', text='T')])
        self.assertTrue(b[1]['content'].startswith(a[1]['content'] + '\n\n' + evidence.HEADER))
        self.assertEqual(rag.build_messages(self.project(), [])[1]['content'], a[1]['content'])

    def test_system_prompt_only_drops_the_no_retrieval_clause(self):
        self.assertNotIn('no\nretrieval', rag.SYSTEM_PROMPT)
        self.assertIn('Retrieved passages:', rag.SYSTEM_PROMPT)
        stripped = rag.SYSTEM_PROMPT.replace(rag.RAG_ADDITION, '')
        restored = stripped.replace(rag._KNOWLEDGE[1], rag._KNOWLEDGE[0]).replace(rag._NO_RETRIEVAL[1], rag._NO_RETRIEVAL[0])
        self.assertEqual(restored, PROMPTS['v3'])

    def test_prompt_edits_fail_loudly_if_shared_prompt_changes(self):
        original = PROMPTS['v3']
        try:
            PROMPTS['v3'] = original.replace('no\nretrieval', 'no retrieval')
            with self.assertRaises(ValueError):
                rag._system_prompt()
        finally:
            PROMPTS['v3'] = original


class MetricTests(unittest.TestCase):
    def test_scores(self):
        rankings = {'q1': ['a', 'b', 'c'], 'q2': ['x', 'y'], 'q3': ['z']}
        qrels = {'q1': {'b': 2, 'c': 1, 'd': 0}, 'q2': {'y': 1}, 'q3': {'z': 0}}
        result = metrics.evaluate(rankings, qrels, ks=(1, 2))
        self.assertEqual(result['scored_queries'], 2)
        self.assertEqual(result['skipped_without_relevant_labels'], 1)
        self.assertAlmostEqual(result['mrr'], 0.5)
        self.assertAlmostEqual(result['recall@2'], (0.5 + 1.0) / 2)
        ideal = 3 + 1 / math.log2(3)
        self.assertAlmostEqual(result['ndcg@2'], ((3 / math.log2(3)) / ideal + (1 / math.log2(3))) / 2)
        self.assertEqual(metrics.collapse(['a#0', 'a#2', 'b#1']), ['a', 'b'])


if __name__ == '__main__':
    unittest.main()
