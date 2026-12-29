# Future scope (NOT implemented)

Everything on this page is **not implemented** in the current prototype.

| Idea | Why it matters | What it would need |
|---|---|---|
| Real counterfeit training data | The current "fake" class is synthetic (rotations / rescales) | Licensed real-vs-counterfeit images, e.g. the Roboflow brand real/fake project (account + licence review) or partner data; brand and authenticity labels kept separate |
| Trained logo detector / localisation | Real photos contain logos in clutter; the current gate is heuristic | Detector trained on LogoDet-3K or FlickrLogos-32 (access request, licence compliance, GPU time) |
| Live webpage / marketplace scanning | Screenshots and listings are the real input stream | Crawler with robots.txt compliance, rate limits, screenshot capture, logo localisation |
| Trademark-registry checks | Authorisation is a legal fact, not a visual one | Integration with registry APIs and human legal review |
| Brand-specific verification | Each brand has official variants and style guides | Curated official references per brand, version history, Siamese/metric-learning models |
| Calibrated multi-source evidence | Seller reputation, price, text and image together | Multimodal data and a risk-scoring framework |
| Deployment | Shared use by analysts | Authentication, rate limiting, audit logs, HTTPS, monitoring, model registry |
| ONNX / quantised CPU inference | Lower latency on modest laptops | Export + measured before/after accuracy and latency |
| Telugu / English explanations | Accessibility for local users | Reviewed translations of the explanation text (not of results) |
| CNN unseen-brand experiment | Brand generalisation is measured for the classical model only | 5 × CNN training runs (~compute budget), same brand folds |

Implemented alternatives in this prototype: a heuristic + kNN input gate (instead of a
trained detector), optional reference similarity with explicit "not verification" labels,
unseen-brand and unseen-manipulation experiments for the classical model, and a synthetic
robustness set.
