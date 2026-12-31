"""Fine-tuning scripts. Every script FINE-TUNES a pretrained backbone; none
trains a model from scratch. All use GPU when available, mixed precision, early
stopping, and checkpoint the best model into the weights directory."""
