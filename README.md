# VL-UniTrack

VL-UniTrack uses visual and language prompts for joint UAV and ground-view visual tracking. This repository contains its core PyTorch modules.

| File | Purpose |
| --- | --- |
| `encoder.py` | Pairs UAV and ground images and encodes them jointly with a supplied Fast-iTPN backbone. |
| `vlvp.py` | Builds viewpoint prompts from a supplied CLIP model, tokenizer, visual templates, and text descriptions. |
| `pcva.py` | Adapts a shared feature map into view-specific features using the prompts. |
| `cmd_loss.py` | Computes confidence-modulated cross-view distillation loss. |
| `__init__.py` | Exposes the core components when imported as a package. |

With PyTorch installed, import the modules from the repository root:

```python
from encoder import UnifiedJointEncoder, pair_views
from vlvp import ViewpointPromptEncoder
from pcva import PromptGuidedCrossViewAdapter
from cmd_loss import confidence_modulated_distillation
```
