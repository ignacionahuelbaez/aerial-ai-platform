# Sprint 2.5: Validación de Paridad de Preprocessing

> **Objetivo**: Diagnosticar y corregir la discrepancia entre nuestro pipeline de preprocessing y el preprocessing interno de Ultralytics YOLOv11.

---

## 1. Resumen del Problema

| Métrica | Sprint 1 (Ultralytics directo) | Sprint 2 (Nuestro Pipeline) | Diferencia |
|---------|-------------------------------|----------------------------|------------|
| **Detecciones** | 5 (bus + 4 personas) | 2 (bus + 1 persona) | **-3 detecciones** |
| **Anclas modelo** | 6,300 | 8,400 | **+33% anclas** |
| **Confianza bus** | 0.9402 | 0.9402 |  Igual |
| **Confianza persona 1** | 0.8882 | 0.9020 | ~1.5% diff |
| **Personas detectadas** | 4 | 1 | **-3 personas** |

---

## 2. Causa Raíz Identificada

### Diferencia en LetterBox

| Parámetro | Nuestro Pipeline | Ultralytics (interno) |
|-----------|------------------|----------------------|
| `LetterBox.auto` | `False` (default nuestro) | `True` (default Ultralytics) |
| `new_unpad` | (480, 640) | (480, 640) |
| **Padding extra** | (0, 80, 0, 80) | (0, 0, 0, 0) |
| **Anclas generadas** | 8,400 | 6,300 |
| **Forma salida modelo** | [1, 84, 8400] | [1, 84, 6300] |

### Explicación Técnica

```python
# Nuestro LetterBox (auto=False)
LetterBox(new_shape=(640, 640), auto=False, stride=32)
# Resultado: padding simétrico para alcanzar 640x640 exacto
# new_unpad = (480, 640)  padding: left=80, right=80
# Modelo ve 640x640  8,400 anclas

# Ultralytics LetterBox (auto=True, default)
LetterBox(new_shape=(640, 640), auto=True, stride=32)
# Resultado: minimum rectangle padding
# new_unpad = (480, 640)  divisible por stride 32  padding: 0
# Modelo ve efectivamente 480x640  6,300 anclas
```

### Por qué afecta las detecciones

1. **Distinto número de anclas**  Distintas predicciones brutas del modelo
2. **Distintas predicciones brutas**  Diferente comportamiento en NMS
3. **NMS distinto**  3 personas con `width=0` en nuestro pipeline (filtradas por filtro de tamaño mínimo)

---

## 3. Evidencia de Diagnóstico

### Comparación de Salidas de Modelo

| Fuente | Output 0 Shape | Output 1 | Anclas |
|--------|---------------|----------|--------|
| **Ultralytics (auto=True)** | [1, 84, 6300] | dict | 6,300 |
| **Nuestro Pipeline** | [1, 84, 8400] | dict | 8,400 |
| **Nuestra LetterBox (auto=False)** | [1, 84, 8400] | dict | 8,400 |
| **Ultralytics LetterBox (auto=True)** | [1, 84, 6300] | dict | 6,300 |

### Detecciones Raw (pre-NMS)

```python
# Ultralytics NMS input (auto=True): [1, 84, 6300]
# Nuestro modelo input: [1, 84, 8400]

# NMS output Ultralytics: 5 detecciones válidas
# NMS output Nuestro: 5 detecciones pero 3 con width=0
```

### Detecciones Finales

| Clase | Ultralytics | Nuestro Pipeline | Estado |
|-------|-------------|------------------|--------|
| bus (5) | 1 (0.9402) | 1 (0.9402) |  |
| person (0) | 4 (0.88-0.62) | 1 (0.90) |  -3 |

---

## 4. Plan de Corrección

### 4.1 Cambio Mínimo Requerido

**Archivo**: `src/aerial/perception/preprocess.py`

```python
# ANTES (línea ~130)
if letterbox:
    resized, scale, padding = letterbox_resize(image, target_shape)

# DESPUÉS - Usar auto=True para paridad con Ultralytics
def letterbox_resize(
    image: np.ndarray,
    target_shape: tuple[int, int] = (640, 640),
    color: tuple[int, int, int] = (114, 114, 114),
    stride: int = 32,
    auto: bool = True,  # CAMBIO: default True para paridad Ultralytics
) -> tuple[np.ndarray, float, tuple[int, int, int, int]]:
    ...
    if auto:
        # Minimum rectangle padding (Ultralytics style)
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)
    ...
```

### 4.2 Actualización de Configuración

**Archivo**: `config/sprint2.yaml`

```yaml
# Agregar parámetro explícito
letterbox: true
letterbox_auto: true      # NUEVO: forzar auto=True
letterbox_stride: 32      # NUEVO: stride del modelo
```

### 4.3 Actualizar `preprocess_frame`

```python
def preprocess_frame(
    image_data: bytes | str | Path,
    target_shape: tuple[int, int] = (640, 640),
    letterbox: bool = True,
    letterbox_auto: bool = True,      # NUEVO
    letterbox_stride: int = 32,       # NUEVO
    normalize: bool = True,
) -> ProcessedFrame:
    ...
    if letterbox:
        resized, scale, padding = letterbox_resize(
            image, target_shape, 
            stride=letterbox_stride,
            auto=letterbox_auto,
        )
```

---

## 5. Plan de Validación Post-Corrección

### 5.1 Test de Paridad Automatizado

```python
# tests/test_preprocessing_parity.py
def test_preprocessing_parity():
    """Verifica que nuestro preprocessing produce resultados idénticos a Ultralytics."""
    
    # 1. Mismo input
    img = cv2.imread('tests/fixtures/bus.jpg')
    
    # 2. Ultralytics reference
    ul_results = ultralytics_model(img)
    
    # 3. Nuestro pipeline
    our_results = our_pipeline.process_image(img)
    
    # 4. Comparar
    assert_detections_equal(ul_results, our_results, tolerance=1e-4)
    
    # Métricas específicas
    assert len(our_results) == len(ul_results)
    for ul, ours in zip(ul_results, our_results):
        assert ul.class_id == ours.class_id
        assert abs(ul.confidence - ours.confidence) < 1e-3
        assert bbox_iou(ul.bbox, ours.bbox) > 0.99
```

### 5.2 Métricas de Aceptación

| Métrica | Target |
|---------|--------|
| **Detecciones idénticas** | 5/5 (bus + 4 personas) |
| **IoU bounding boxes** | > 0.99 |
| **Diferencia confianza** | < 0.001 |
| **Tensor diff (pre-NMS)** | 0.0 (píxel a píxel) |
| **Anclas modelo** | 6,300 (igual a Ultralytics) |

### 5.3 Tests de Regresión

- [ ] Imagen original (bus.jpg)  5 detecciones
- [ ] Imagen solo personas  N detecciones
- [ ] Imagen solo vehículos  N detecciones
- [ ] Diferentes resoluciones (1080p, 4K, 720p)
- [ ] Diferentes aspect ratios (16:9, 4:3, 1:1)
- [ ] Modelo yolo11n, yolo11s, yolo11m

---

## 6. Riesgos y Mitigación

| Riesgo | Probabilidad | Impacto | Mitigación |
|--------|--------------|---------|------------|
| **Romper compatibilidad con modelos custom** | Baja | Medio | Mantener `auto` configurable, default True |
| **Cambiar comportamiento en producción** | Media | Alto | Test de regresión obligatorio antes de merge |
| **Diferentes strides en modelos futuros** | Baja | Bajo | `stride` configurable, default 32 |
| **Performance degradation** | Baja | Bajo | Benchmark antes/después (target: <5% overhead) |

---

## 7. Cronograma Estimado

| Tarea | Duración | Responsable |
|-------|----------|-------------|
| 1. Implementar `auto=True` en `letterbox_resize` | 2 horas | Dev |
| 2. Actualizar `preprocess_frame` y config | 1 hora | Dev |
| 3. Test de paridad automatizado | 3 horas | QA/Dev |
| 4. Tests de regresión (5 modelos, 10 imágenes) | 4 horas | QA |
| 5. Documentación y PR | 1 hora | Dev |
| **Total** | **~11 horas** | |

---

## 8. Criterios de Finalización (Definition of Done)

- [ ] `letterbox_resize` usa `auto=True` por defecto
- [ ] Test de paridad pasa: 5/5 detecciones idénticas a Ultralytics
- [ ] Tensor diff pre-NMS = 0.0
- [ ] Anclas modelo = 6,300 (igual a Ultralytics)
- [ ] Tests de regresión pasan (5 modelos × 10 imágenes)
- [ ] Documentación actualizada
- [ ] PR aprobado y mergeado a `main`

---

## 9. Referencias Técnicas

- **Ultralytics LetterBox**: `ultralytics/data/augment.py` - clase `LetterBox`
- **Ultralytics Preprocess**: `ultralytics/engine/predictor.py` - `BasePredictor.pre_transform`
- **Ultralytics NMS**: `ultralytics/utils/nms.py` - `non_max_suppression`
- **Model Strides**: `model.stride` = [8, 16, 32] para YOLOv11

---

> **Nota**: Esta corrección es **crítica** para la confiabilidad del pipeline. Sin paridad de preprocessing, cualquier mejora posterior (tracking, geo-registro, video) heredará errores sistemáticos.
>
> **Próximo Sprint**: Solo proceder a Sprint 3 (Video/Tracking) tras validar paridad completa.