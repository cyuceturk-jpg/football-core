# futbol-core

[English](README.md)

Tek kameralı futbol analitiği. Bir maç ya da antrenman videosunu okur; kare başına tablolar (oyuncu, top, takım), saha radarı, ısı haritaları, paslar ve tek sayfalık HTML rapor üretir. Video akış olarak işlenir, uzun kliplerde bellek sabit kalır.

Hat: RF-DETR tespiti → BoT-SORT takibi → kamera hareketi → forma renginden takım ayrımı → top aşaması → elle girilen homografi ile saha metresi → istatistik.

## Hızlı kurulum

Python 3.11+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[models,dev]"
pytest                      # modelsiz testler; ağırlık ya da klip gerekmez
```

Apple Silicon (MPS) ve NVIDIA (CUDA) varsa kullanılır; yoksa CPU.

## Bir klip işle

```bash
futbol-bench path/to/clip.mp4 --preview     # tespit, takip, takım, top -> runs/<klip>-<zaman>/
futbol-bench path/to/clip.mp4 --detector-size nano --max-seconds 30   # hızlı deneme
futbol-bench path/to/clip.mp4 --weights my_finetune.pth               # kendi ağırlığın
```

Varsayılanlar `configs/default.yaml` içinde; `futbol-bench --help` tüm seçenekleri listeler (kişi eşiği, döşeme, takipçi, her aşamanın anahtarı). Koşu klasöründe parquet tabloları ve `report.json` olur.

## Rapor üret

Saha metresi için homografi gerekir: görüntüdeki 4+ noktanın saha koordinatlarıyla eşlendiği bir YAML, `configs/homography/<klip>.yaml` yoluna konur (biçim: `src/futbol/radar.py`).

```bash
futbol-report <klip> --lang tr                          # runs/<koşu>/match_report.html
futbol-report <klip> --lang tr --measured measured.json # kendi doğruluk sayılarını ekler
```

`measured.json` isteğe bağlıdır: `{"ball_wrong": 2, "ball_total": 35, "ball_found": 30}`. Verilmezse rapor top doğruluğunun ölçülmediğini yazar.

Diğer araçlar: `futbol-radar`, `futbol-stats`, `futbol-passes`, `futbol-render` (üzerine çizilmiş video). Fine-tune: `notebooks/rfdetr_small_finetune_colab.ipynb` (kendi COCO-format veri setini getir).

## Bilinen sınırlar

- **Top:** en zor nesne. Kendi 35 elle etiketli karemizde hattın topu yaklaşık %6 yanlıştı (35'te 2), 3 karede boştu; top görülmeyen yerlerde pas ve sahiplik eksik kalır. Kendi görüntünde ölç.
- **Homografi kayması:** noktalar elle girilir ve kamera hareketiyle taşınır, bu yüzden kayar. Mesafe, hız ve ısı haritası yaklaşıktır.
- **İz ≠ oyuncu:** takip koparsa aynı oyuncu yeni ID alır. Forma numarası okunmaz.
- Takım ayrımı forma renginden; uzak oyuncu, gölge ve kaleci yanlış çıkabilir. Pas tespiti deneyseldir.

## Lisans

Apache-2.0 (`LICENSE`). Bağımlılıklar ve lisansları: `THIRD_PARTY.md`. AGPL/GPL kodu kullanılmaz. Ağırlık ve eğitim verisi pakete dahil değildir; kendi veri ve ağırlıklarının lisansını kontrol et.
