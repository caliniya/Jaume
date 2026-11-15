from .modeling import JaumeConfig, JaumeEmbeddingModel, CausalBackbone
from .inference import JaumeEmbedding, save_pretrained
from .losses import MultipleNegativesRankingLoss, MatryoshkaLoss
__version__ = "0.2.0"
