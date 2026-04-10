# Model implementations for POS tagging
from .baseline import MajorityBaseline
from .crf_model import CRFTagger
from .bilstm import BiLSTMTagger
from .bilstm_crf import BiLSTMCRF
from .transformer import TransformerTagger
