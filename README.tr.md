# football-core

[![tests](https://github.com/cyuceturk-jpg/football-core/actions/workflows/tests.yml/badge.svg)](https://github.com/cyuceturk-jpg/football-core/actions/workflows/tests.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

[English](README.md)

Tek kameralı futbol analitiği. Bir maç ya da antrenman videosunu okur; kare başına tablolar (oyuncu, top, takım), saha radarı, ısı haritaları, paslar ve tek sayfalık HTML rapor üretir. Video akış olarak işlenir, uzun kliplerde bellek sabit kalır.

Hat: RF-DETR tespiti → BoT-SORT takibi → kamera hareketi → forma renginden takım ayrımı → top aşaması → elle girilen homografi ile saha metresi → istatistik.

## Demo

Sabit panorama klibi: tespit, takip ve takımlar (solda), saha radarı (sağda) ve tek sayfalık rapor. Tüm sayılar yaklaşıktır; bkz. Bilinen sınırlar.

![Önizleme ve radar](docs/media/demo.gif)

![Saha radarı](docs/media/radar.gif)

<img src="docs/media/report.png" alt="Tek sayfalık maç raporu" width="600">

[Örnek rapor (etkileşimli: ısı haritası için bir oyuncu satırına tıklayın)](https://cyuceturk-jpg.github.io/football-core/reports/sample_report.tr.html)

Takım renkleri: `--palette kit` (varsayılan: A beyaz, B lacivert, yeşil saha) veya `--palette contrast` (A mavi, B kırmızı).

Yüz tanıma yok, oyuncu kimliği yok: oyuncular iz olarak izlenir, yalnız konum ve forma rengiyle ayrılır.

Görüntü: SoccerTrack v2'den tek bir panoramik maç videosu (Scott, Uchida, Kuroda, Kim, Fujii, 2025; https://huggingface.co/datasets/atomscott/soccertrack-v2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) lisanslı. Değişiklikler: 45 saniyelik kesit, saha alanına kırpma, tespit, takip ve istatistik üst katmanları eklendi. Yalnız video kullanıldı; veri setinin etiketleri ve kodu kullanılmadı.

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
futbol-report <klip>                                    # runs/<koşu>/match_report.en.html + match_report.tr.html
futbol-report <klip> --lang tr --measured measured.json # yalnız tek dil; kendi doğruluk sayılarını ekler
```

`measured.json` isteğe bağlıdır: `{"ball_wrong": 2, "ball_total": 35, "ball_found": 30}`. Verilmezse rapor top doğruluğunun ölçülmediğini yazar.

Diğer araçlar: `futbol-radar`, `futbol-stats`, `futbol-passes`, `futbol-render` (üzerine çizilmiş video). Fine-tune: `notebooks/rfdetr_small_finetune_colab.ipynb` (kendi COCO-format veri setini getir).

## Desteklenen kamera türleri

| Kamera | Saha metresi nasıl bulunur | Config dosyaları | Giriş noktası |
|---|---|---|---|
| **Hareketli yayın** (pan/tilt/zoom) | elle girilen saha noktaları, kamera hareketi takibiyle kare kare taşınır (kare başına bir homografi) | `configs/default.yaml` + `configs/homography/<klip>.yaml` | `futbol-bench`, `futbol-report` |
| **Sabit panorama** (tek birleştirilmiş geniş görüntü, kamera oynamaz) | elle girilen noktalara oturtulan tek silindirik model (pan açısı, odak uzaklığı, satır merkezi + homografi); kare başına hareket yok | `configs/panorama.yaml` + `configs/homography/panorama.yaml` (15 nokta) | `scripts/panorama_*.py` |

Panorama yolu (saha bandında döşemeli tespit, tribün ve yedek kulübesini eleyen saha çokgeni, sabit kameraya göre ayarlı takipçi) bu sırayla çalışır; her betiğin başında kullanım satırı vardır:

```bash
python scripts/panorama_run.py detect KLIP dets.npz --weights my_finetune.pth   # yavaş, bir kez; tespitler önbelleğe yazılır
python scripts/panorama_run.py run KLIP dets.npz                               # izler, takımlar, top -> runs/panorama
python scripts/panorama_homography.py KLIP configs/homography/panorama.yaml runs/panorama/homography_points.jpg
python scripts/panorama_radar.py runs/panorama                                 # saha metresi + istatistik tabloları
cp runs/panorama/player_stats.csv runs/panorama/player_stats_v1.csv            # panorama_stats.py bu kopyayı okur
python -m futbol.passes runs/panorama && python scripts/panorama_stats.py runs/panorama
python scripts/panorama_ball_check.py KLIP runs/panorama                       # 20 karelik görsel top kontrolü
python scripts/panorama_report.py runs/panorama [--measured measured.json]     # HTML rapor, "deneysel" rozetleri
```

**Yeni kamera için config yazmak**

1. *Yayın:* `configs/homography/<örnek>.yaml` dosyasını kopyala. 4+ noktayı `image: [x, y]` (piksel) ve `pitch: [x, y]` (metre, 105 × 68, başlangıç bir köşede) olarak gir. Noktaları sahaya yay, klibin `frame:` karesinde oku. `scripts/homography_check.py` ile kontrol et.
2. *Sabit panorama:* `configs/panorama.yaml` ve `configs/homography/panorama.yaml` dosyalarını kopyala. Nokta dosyasında `image_size: [genişlik, yükseklik]`, `model: cylindrical`, `pitch_length` / `pitch_width` ve sahanın uzak yarısı dahil 12+ nokta ver (silindir iki sırayı da görmeli). `scripts/panorama_homography.py` her model için bir noktayı dışarıda bırakma hatasını metre olarak yazar; silindiri yalnız `single_H`'ten iyiyse al. `configs/panorama.yaml` içinde `crop` (saha bandı), `tile` (model girişi kadar), `pitch_polygon` (`scripts/panorama_polygon.py` öneri verir) ve gerekirse atıf kutusu için `source_note` ayarla.
3. Saha ölçüsü sahada ölçülmediyse varsayımdır; mesafe ve hızlar onunla orantılı kayar.

## Bilinen sınırlar

- **Top:** en zor nesne. Kendi 35 elle etiketli karemizde hattın topu yaklaşık %6 yanlıştı (35'te 2), 3 karede boştu; top görülmeyen yerlerde pas ve sahiplik eksik kalır. Kendi görüntünde ölç.
- **Homografi kayması:** noktalar elle girilir ve kamera hareketiyle taşınır, bu yüzden kayar. Mesafe, hız ve ısı haritası yaklaşıktır.
- **İz ≠ oyuncu:** takip koparsa aynı oyuncu yeni ID alır. Forma numarası okunmaz.
- Takım ayrımı forma renginden; uzak oyuncu, gölge ve kaleci yanlış çıkabilir. Pas tespiti deneyseldir.

## Lisans

Apache-2.0 (`LICENSE`). Bağımlılıklar ve lisansları: `THIRD_PARTY.md`. AGPL/GPL kodu kullanılmaz. Ağırlık ve eğitim verisi pakete dahil değildir; kendi veri ve ağırlıklarının lisansını kontrol et.
