# feature-matching

Harris köşe tespiti, ölçek uzayı, tanımlayıcı çıkarımı ve eşleştirme (`src/`).

## Veri

Oxford Affine Covariant Regions veri seti (bark, bikes, boat, graf, leuven, trees, ubc, wall)
repoya dahil değildir. İndirip şu yapıda `data/oxford/` altına koyun:

```
data/oxford/<sahne>/img1.ppm ... img6.ppm
data/oxford/<sahne>/H1to2p ... H1to6p
```

## Gereksinimler

numpy, opencv-python, matplotlib
