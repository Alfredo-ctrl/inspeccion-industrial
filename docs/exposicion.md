# Guía de Exposición

## 1. ¿Cuál es el problema?

En la manufactura de piezas de fundición, el control de calidad visual se hace manualmente por operadores humanos. Esto es lento, subjetivo y propenso a errores. Nuestro sistema automatiza esta inspección usando Deep Learning.

## 2. ¿Qué dataset usamos?

"Casting Product Image Data for Quality Inspection" de Kaggle. Contiene ~7,348 imágenes reales de impellers de bomba sumergible, fotografiados desde arriba. Dos clases: piezas correctas (OK) y defectuosas (defectos de fundición como porosidad, grietas, deformaciones).

## 3. ¿Por qué el MLP no es ideal?

El MLP aplana la imagen en un vector unidimensional, perdiendo toda la estructura espacial. No puede detectar bordes, texturas ni patrones locales. Funciona, pero con accuracy limitada comparada con una CNN.

## 4. ¿Qué solucionó la CNN?

La CNN preserva la estructura espacial. Sus filtros convolucionales detectan bordes, texturas y patrones de defectos en cualquier posición de la imagen. Mejora significativa en accuracy y F1-score.

## 5. ¿Qué problema tuvo el modelo?

Sobreajuste: el modelo sin regularización memoriza los datos de entrenamiento pero no generaliza bien a datos nuevos. La brecha entre accuracy de entrenamiento y validación lo demuestra.

## 6. ¿Qué hizo Data Augmentation?

Aplicamos rotaciones, zoom, desplazamientos y flips aleatorios para generar variaciones de las imágenes durante el entrenamiento. Esto fuerza al modelo a aprender características robustas, no memorizar imágenes específicas.

## 7. ¿Qué es Transfer Learning?

En lugar de entrenar desde cero, usamos MobileNetV2, un modelo que ya aprendió a detectar características visuales a partir de millones de imágenes (ImageNet). Aprovechamos ese conocimiento previo y lo adaptamos a nuestro problema industrial.

## 8. ¿Por qué MobileNetV2?

Es un modelo ligero, eficiente y rápido. Diseñado para dispositivos móviles y edge computing, ideal para aplicaciones industriales en tiempo real. Usa depthwise separable convolutions que reducen parámetros sin sacrificar precisión.

## 9. ¿Qué resultados obtuvimos?

Ver la tabla comparativa en results/. El modelo con Fine-Tuning obtiene los mejores resultados. Los falsos negativos son especialmente críticos: una pieza defectuosa clasificada como correcta podría causar fallas en el producto final.

## 10. ¿Cómo funciona la aplicación?

El usuario sube una imagen de una pieza de fundición. El modelo la procesa, clasifica y muestra el resultado con nivel de confianza. Interfaz web construida con Gradio, estética industrial.

## 11. ¿Qué pasa cuando subimos una pieza defectuosa?

El indicador cambia a rojo, muestra "DEFECTUOSA" con la confianza, y recomienda rechazar la pieza. Si es correcta, indicador verde, "CORRECTA", pieza aprobada.

## 12. ¿Qué conclusiones obtuvimos?

- El MLP es insuficiente para visión computacional.
- Las CNN capturan información espacial esencial.
- La regularización (Dropout) previene sobreajuste.
- Data Augmentation mejora la robustez.
- Transfer Learning con MobileNetV2 supera a modelos entrenados desde cero.
- El Fine-Tuning permite ajustar el modelo preentrenado a nuestro dominio específico.
- Un sistema de inspección visual con IA es factible y puede asistir (no reemplazar) al operador humano.

---

## Explicación de 2 minutos

> Desarrollamos un sistema de inspección visual automática para piezas de fundición industrial. Usamos un dataset real de más de 7,000 imágenes de impellers de bomba sumergible.
>
> Empezamos con un MLP para demostrar sus limitaciones: al aplanar la imagen pierde información espacial. Luego construimos una CNN que detecta bordes, texturas y defectos automáticamente.
>
> Implementamos Dropout para prevenir sobreajuste y Data Augmentation para aumentar la robustez con rotaciones y variaciones.
>
> El mejor resultado se obtiene con Transfer Learning usando MobileNetV2, un modelo preentrenado en millones de imágenes que adaptamos a nuestro problema industrial mediante Fine-Tuning.
>
> Finalmente desplegamos el modelo en una aplicación web donde se sube la foto de una pieza y el sistema indica si es correcta o defectuosa con un nivel de confianza.
>
> En inspección industrial, lo más crítico son los falsos negativos: una pieza defectuosa que pasa como correcta. Nuestro modelo prioriza detectar defectos.
