"""Dense encoder and cross-encoder reranker (BGE), loaded with plain transformers.

Revisions are pinned so the evidence is reproducible. torch and transformers are
imported lazily so the rest of the retrieval code and its tests run without them.
"""
import importlib.metadata

EMBED_MODEL = 'BAAI/bge-base-en-v1.5'
EMBED_REVISION = 'a5beb1e3e68b9ab74eb54cfd186867f64f240e1a'
RERANK_MODEL = 'BAAI/bge-reranker-base'
RERANK_REVISION = '2cfc18c9415c912f9d8155881c133215df768a70'
QUERY_PREFIX = 'Represent this sentence for searching relevant passages: '
MAX_LENGTH = 512


def device_name(device):
    import torch
    return torch.cuda.get_device_name(0) if str(device).startswith('cuda') else 'cpu'


class Embedder:
    def __init__(self, device='cuda', batch_size=128):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch, self.device, self.batch_size = torch, device, batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL, revision=EMBED_REVISION)
        dtype = torch.float16 if str(device).startswith('cuda') else torch.float32
        self.model = AutoModel.from_pretrained(EMBED_MODEL, revision=EMBED_REVISION, dtype=dtype).to(device).eval()
        self.metadata = dict(model=EMBED_MODEL, revision=EMBED_REVISION, pooling='cls_l2', dtype=str(dtype),
                             query_prefix=QUERY_PREFIX, max_length=MAX_LENGTH, device=device_name(device))

    def encode(self, texts, query=False):
        torch = self.torch
        chunks = []
        with torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                batch = [QUERY_PREFIX + t if query else t for t in texts[start:start + self.batch_size]]
                tokens = self.tokenizer(batch, padding=True, truncation=True, max_length=MAX_LENGTH,
                                        return_tensors='pt').to(self.device)
                cls = self.model(**tokens).last_hidden_state[:, 0].float()
                chunks.append(torch.nn.functional.normalize(cls, dim=-1))
        return torch.cat(chunks) if chunks else torch.empty(0, self.model.config.hidden_size, device=self.device)

    def top(self, query_vectors, passage_vectors, k):
        """Row-wise indices of the k most similar passages (cosine similarity)."""
        scores = query_vectors @ passage_vectors.T
        return scores.topk(min(k, scores.shape[1]), dim=1).indices.tolist()


class Reranker:
    def __init__(self, device='cuda', batch_size=64):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch, self.device, self.batch_size = torch, device, batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(RERANK_MODEL, revision=RERANK_REVISION)
        dtype = torch.float16 if str(device).startswith('cuda') else torch.float32
        self.model = AutoModelForSequenceClassification.from_pretrained(
            RERANK_MODEL, revision=RERANK_REVISION, dtype=dtype).to(device).eval()
        self.metadata = dict(model=RERANK_MODEL, revision=RERANK_REVISION, dtype=str(dtype),
                             max_length=MAX_LENGTH, device=device_name(device))

    def score(self, pairs):
        torch = self.torch
        scores = []
        with torch.inference_mode():
            for start in range(0, len(pairs), self.batch_size):
                batch = pairs[start:start + self.batch_size]
                tokens = self.tokenizer([q for q, _ in batch], [p for _, p in batch], padding=True,
                                        truncation=True, max_length=MAX_LENGTH, return_tensors='pt').to(self.device)
                scores.extend(self.model(**tokens).logits[:, 0].float().tolist())
        return scores


def package_versions():
    return {name: importlib.metadata.version(name) for name in ('torch', 'transformers')}
