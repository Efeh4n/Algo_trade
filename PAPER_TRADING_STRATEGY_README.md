# Paper Trading Strategy README

Bu dokuman, mevcut Alpaca paper trading akisini anlatir. Sistem su an tam
otomatik bir alpha stratejisi degildir. Mevcut haliyle yaptigi is:

- Alpaca paper hesabi ile baglanti kurmak
- BTC/USD gibi crypto paritelerinde paper emir hazirlamak
- Emir gondermeden once dry-run yapmak
- Pozisyon buyuklugunu quantity, notional veya risk yuzdesine gore hesaplamak
- Paper emri Alpaca'ya gondermek
- Gonderilen emri lokal SQLite veritabanina kaydetmek
- Acik pozisyonu ve fiyat verisini terminalden izlemek
- Acik paper pozisyonu stop-loss, take-profit ve trailing stop ile lokal olarak
  izleyip sart olusunca kapatma emri gondermek

## Genel Akis

1. `.env` icinden Alpaca paper API key ve secret okunur.
2. `paper-account` komutu hesap durumunu kontrol eder.
3. `paper-trade` komutu emir niyetini olusturur.
4. Varsayilan mod dry-run'dir; emir gonderilmez.
5. `--submit` verilirse emir Alpaca paper endpoint'ine gonderilir.
6. Basarili emir lokal DB'ye kaydedilir.
7. `paper-positions` ve `crypto-quote` ile pozisyon/fiyat izlenir.
8. `paper-guard` komutu acik pozisyonu izler ve exit kurallari tetiklenirse
   paper close order gonderir.

## Paper Hesap Kontrolu

```bash
PYTHONPATH=src python -m quant_platform.cli paper-account
```

Bu komut para kullanmaz, emir gondermez. Sadece hesabi, pozisyon sayisini ve
acik emir sayisini okur.

## Fiyat Izleme

Alpaca crypto data endpoint'lerinde farkli lokasyonlar var. `us` bazen stale
kalabiliyor. Bu yuzden `--loc auto` kullanmak daha guvenli:

```bash
PYTHONPATH=src python -m quant_platform.cli crypto-quote --symbols BTC/USD --source quote --loc auto --watch --interval 2
```

Son islem fiyatini izlemek icin:

```bash
PYTHONPATH=src python -m quant_platform.cli crypto-quote --symbols BTC/USD --source trade --loc auto --watch --interval 2
```

`Age` kolonu verinin kac saniyelik oldugunu gosterir. Fiyat degismiyor ama
`Age` kucukse veri tazedir; sadece fiyat ayni seviyede islem goruyordur.
`Age` surekli buyuyorsa veri kaynagi stale kalmistir.

## Pozisyon Izleme

Acik paper pozisyonlari bir kez gormek:

```bash
PYTHONPATH=src python -m quant_platform.cli paper-positions --live-quote --price-source quote --loc auto
```

Canli izlemek:

```bash
PYTHONPATH=src python -m quant_platform.cli paper-positions --live-quote --price-source quote --loc auto --watch --interval 2
```

`--price-source quote`, bid/ask midpoint ile pozisyon degerini hesaplar.
`--price-source trade`, son islem fiyatini kullanir.

## Emir Gonderme Modlari

### 1. Quantity ile emir

Kucuk test emri:

```bash
PYTHONPATH=src python -m quant_platform.cli paper-trade --symbol BTC/USD --qty 0.0002
```

Bu dry-run'dir. Emir gondermez.

Gondermek icin:

```bash
PYTHONPATH=src python -m quant_platform.cli paper-trade --symbol BTC/USD --qty 0.0002 --submit
```

### 2. Notional ile emir

Yaklasik 20,000 dolarlik BTC/USD paper pozisyonu acmak:

```bash
PYTHONPATH=src python -m quant_platform.cli paper-trade --symbol BTC/USD --notional 20000
```

Bu dry-run'dir. Emir gondermez.

Gondermek icin:

```bash
PYTHONPATH=src python -m quant_platform.cli paper-trade --symbol BTC/USD --notional 20000 --submit
```

Not: Emir mevcut pozisyona eklenir. Zaten 12 dolarlik BTC pozisyonu varsa,
`--notional 20000` sonrasi toplam pozisyon yaklasik 20,012 dolar olur.

### 3. Risk yuzdesine gore pozisyon boyutlandirma

Risk bazli hesap:

```text
risk_dollars = portfolio_value * risk_pct / 100
position_notional = risk_dollars / (stop_loss_pct / 100)
```

Ornek:

```text
Portfolio value: $100,000
Risk: 1%
Risk dollars: $1,000
Stop distance: 5%
Position notional: $1,000 / 0.05 = $20,000
```

Dry-run:

```bash
PYTHONPATH=src python -m quant_platform.cli paper-trade --symbol BTC/USD --risk-pct 1 --stop-loss-pct 5
```

Gondermek icin:

```bash
PYTHONPATH=src python -m quant_platform.cli paper-trade --symbol BTC/USD --risk-pct 1 --stop-loss-pct 5 --submit
```

Onemli: Bu komut pozisyon buyuklugunu stop mesafesi varsayimina gore hesaplar,
ama stop seviyesini broker'a tek basina yerlestirmez. Gercek cikis yonetimi
icin `paper-guard` terminalde calisir durumda olmalidir.

## Otomatik Cikis Guard

`paper-guard`, acik pozisyonu broker'dan okur, Alpaca crypto market data ile
fiyati izler ve asagidaki kurallardan biri tetiklenirse pozisyonu ters yonde
market emirle kapatir:

- `--stop-loss-pct`: Giris fiyatindan yuzde zarar seviyesi.
- `--take-profit-pct`: Giris fiyatindan yuzde kar hedefi.
- `--trailing-stop-pct`: Pozisyon lehine gorulen en iyi fiyattan yuzde geri
  cekilme seviyesi.

Once dry-run olarak izle:

```bash
PYTHONPATH=src python -m quant_platform.cli paper-guard --symbol BTC/USD --stop-loss-pct 5 --take-profit-pct 10 --trailing-stop-pct 3 --price-source quote --loc auto --interval 2
```

Bu mod hicbir emir gondermez. Tetik olursa sadece "kapatirdim" der.

Paper hesabinda gercek kapatma emri gondermesini istiyorsan:

```bash
PYTHONPATH=src python -m quant_platform.cli paper-guard --symbol BTC/USD --stop-loss-pct 5 --take-profit-pct 10 --trailing-stop-pct 3 --price-source quote --loc auto --interval 2 --submit
```

Durdurmak icin `Ctrl+C`.

Onemli: Bu lokal bir otomasyon dongusudur. Terminal/proses kapanirsa guard da
durur; stop, target veya trailing stop broker tarafinda aktif kalmaz.

## Emir Tipleri

Crypto paper trade icin desteklenen emir tipleri:

- `market`
- `limit`
- `stop_limit`

Crypto time-in-force:

- `gtc`
- `ioc`

Ornek limit emir dry-run:

```bash
PYTHONPATH=src python -m quant_platform.cli paper-trade --symbol BTC/USD --notional 20000 --order-type limit --limit-price 63000
```

## Veritabani

Lokal DB:

```text
data/processed/quant_platform.db
```

Basarili `--submit` emirleri lokal veritabanina kaydedilir. Alpaca broker
pozisyonlari ise `paper-positions` ile broker'dan okunur.

## Mevcut Limitasyonlar

- Bu henuz tam otomatik trade stratejisi degil.
- Sinyal ureten alpha modeli paper trading'e baglanmis degil.
- Stop-loss, take-profit ve trailing stop lokal `paper-guard` prosesi ile
  calisir; proses kapanirsa koruma durur.
- Position reconciliation temel seviyede.
- Fiyat izleme REST polling ile yapiliyor; tick-by-tick WebSocket degil.
- Alpaca crypto data lokasyonlari bazen stale kalabiliyor; `--loc auto`
  kullanmak daha saglikli.

## Sonraki Mantikli Adimlar

1. Strategy signal -> risk sizing -> broker order -> paper guard akisini tek
   komutta birlestirmek.
2. Mevcut pozisyonu okuyup hedef notional'a gore sadece fark kadar emir
   gondermek.
3. Guard state'i DB'ye yazarak proses restart sonrasi trailing high-water
   bilgisini devam ettirmek.
4. WebSocket crypto stream ekleyerek daha canli fiyat izlemek.
5. Alpaca fill/position reconciliation'i lokal DB ile senkronize etmek.

## Guvenlik Notu

Bu proje research ve paper trading amaclidir. Paper trading gercek para
kullanmaz, ama canli piyasadaki slippage, likidite ve emir davranisi paper
ortamdan farkli olabilir. Buradaki hicbir sey finansal tavsiye degildir.
