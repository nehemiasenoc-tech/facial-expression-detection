# Exportación original de Label Studio

Esta carpeta conserva una copia sin modificar de la exportación `YOLO with Images`
realizada desde Label Studio.

Contenido confirmado:

- `images/`: 500 imágenes.
- `labels/`: 500 archivos de etiquetas YOLO.
- `classes.txt`: una clase, `face`.
- `notes.json`: metadatos de la exportación.

No se debe entrenar directamente desde esta carpeta. El dataset dividido en
`train`, `val` y `test` se genera en `data/detection/`.
