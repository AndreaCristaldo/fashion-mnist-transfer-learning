# Transfer Learning con Autoencoder (Fashion-MNIST)

## Etapa 1 (Autoencoder)
Entrena un autoencoder MLP para aprender un espacio latente y guarda el encoder.

Ejecutar:
python -m src.train_stage1_autoencoder

Salida:
- artifacts/stage1/autoencoder.keras
- artifacts/stage1/encoder.keras
- artifacts/stage1/decoder.keras
- artifacts/stage1/metrics.json

## Etapa 2 (Transfer Learning)
Carga el encoder preentrenado, lo congela y entrena un clasificador encima.

Ejecutar:
python -m src.train_stage2_classifier

Salida:
- artifacts/stage2/classifier.keras
- artifacts/stage2/metrics.json

## Evaluación
python -m src.evaluate