"""Generates the thin Kaggle notebooks from one shared bootstrap cell.

Run: python notebooks/build_notebooks.py [name ...]   (no names: all notebooks)

Logic lives in src/bright_al (unit-tested); notebooks only fetch the code and call it.
"""
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
META = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"}}

BOOTSTRAP = '''import base64, json, os, shutil, subprocess, sys, time
from pathlib import Path

OUR_REPO = "https://github.com/emirhanok1/bright-turkey-active-learning.git"
OUR_REF = "main"  # the resolved commit is logged below
WORK = Path("__WORK__")
CODE = Path("/tmp/f2_code")
WORK.mkdir(parents=True, exist_ok=True)


def run(cmd: list, secrets: tuple = ()) -> str:
    """Run a command; never echo it, and redact secrets from any error output."""
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        msg = p.stdout + p.stderr
        for s in secrets:
            msg = msg.replace(s, "***")
        raise RuntimeError(msg[-2000:])
    return p.stdout.strip()


def fetch(url: str, ref: str, dest: Path, token: str = "") -> str:
    """Shallow checkout of one ref (branch or commit) and its resolved commit id."""
    shutil.rmtree(dest, ignore_errors=True)
    basic = base64.b64encode(f"x-access-token:{token}".encode()).decode() if token else ""
    auth = ["-c", f"http.extraHeader=Authorization: Basic {basic}"] if token else []
    run(["git", "init", "-q", str(dest)])
    run(["git", "-C", str(dest), *auth, "fetch", "-q", "--depth", "1", url, ref], secrets=(token, basic) if token else ())
    run(["git", "-C", str(dest), "checkout", "-q", "FETCH_HEAD"])
    return run(["git", "-C", str(dest), "rev-parse", "HEAD"])


from kaggle_secrets import UserSecretsClient
token = UserSecretsClient().get_secret("GITHUB_TOKEN")
our_commit = fetch(OUR_REPO, OUR_REF, CODE / "ours", token)
del token
sys.path.insert(0, str(CODE / "ours" / "src"))
from bright_al.models import BRIGHT_COMMIT, BRIGHT_REPO
bright_commit = fetch(BRIGHT_REPO, BRIGHT_COMMIT, CODE / "BRIGHT")
assert bright_commit == BRIGHT_COMMIT
BRIGHT_ROOT = CODE / "BRIGHT"
print("our commit:", our_commit, "| BRIGHT commit:", bright_commit)'''

CONTEXT = '''import torch
from bright_al import pilot
from bright_al.splits import SplitManifest

assert torch.cuda.is_available(), "select the GPU T4 x2 accelerator"
ctx = pilot.PilotContext(data=pilot.find_data_root(), bright_root=BRIGHT_ROOT,
                         manifest=SplitManifest.load(CODE / "ours" / "splits" / "split_manifest.csv"),  # hash-checked
                         out=WORK, device=torch.device("cuda:0"))'''

PILOT = [
    """# F2 · Hesaplama pilotu

**Kaggle'da nasıl çalıştırılır:**
- Accelerator **GPU T4 x2**, **Internet açık**.
- **Add Input** → Your Datasets → `bright-v24-turkey-noto`.
- **Add-ons → Secrets** → `GITHUB_TOKEN` bu notebook'a bağlı olsun.
- **Save Version → Save & Run All (Commit)**.

**Ne yapar:**
1. Kodumuzu (repo, `main`) ve BRIGHT'ı (sabit commit) çeker, commit'leri kayda geçirir. Bölme manifestini SHA-256 ile doğrular.
2. DamageFormer ve U-Net zero-shot modellerini Türkiye'nin 1.114 karosunda makalenin protokolüyle çalıştırır (tam karo, TTA yok, arka plan dahil 4 sınıflı mIoU) ve makaleyle (37,20 / 37,82) karşılaştırır. Bizim test bölmemizde bina düzeyi metrikleri hesaplar. 100 havuz karosunda karışık hassasiyetli tahminin hızını ve fp32 ile uyumunu ölçer.
3. Eğitim adımı süresini ve en yüksek belleği ölçer: crop 640; batch 16/8/4; fp32 ve fp16.
4. Kaldığı yerden devam için tam checkpoint yazar, kaydetme ve yükleme sürelerini ölçer.
5. İki T4'te iki koşunun aynı anda çalışmasını tek koşuyla karşılaştırır.

Sonuçlar `/kaggle/working/f2/` altında: `f2_results.json`, bina düzeyi tahminler, `resume_damageformer.pt`.""",
    BOOTSTRAP.replace("__WORK__", "/kaggle/working/f2"),
    CONTEXT + '''
results = {"env": pilot.environment(ctx, {"our_commit": our_commit, "bright_commit": bright_commit})}
pilot.save(results, ctx)
print(json.dumps(results["env"], indent=2))''',
    '''turkey = ctx.store.tile_ids("turkey-earthquake")
assert len(turkey) == 1114
for arch in ("damageformer", "unet"):
    model = pilot.load_zero_shot(ctx, arch)  # strict state_dict load
    results[f"zeroshot_{arch}"] = r = pilot.zero_shot_report(ctx, model, arch, turkey, workers=max(1, os.cpu_count() - 1))
    del model
    torch.cuda.empty_cache()
    pilot.save(results, ctx)
    print(f"{arch}: mIoU {r['miou_all_tiles']} (paper {r['paper_miou']}), test destroyed recall "
          f"{r['building_test']['recall_destroyed']:.3f}, {r['seconds_per_tile_mean']} s/tile")''',
    '''results["train_sweep"] = pilot.train_sweep(ctx)
results["best_damageformer"] = pilot.best_setting(results["train_sweep"])
results["checkpoint"] = pilot.checkpoint_report(ctx, results["best_damageformer"])
torch.cuda.empty_cache()
pilot.save(results, ctx)
print(json.dumps({k: results[k] for k in ("best_damageformer", "checkpoint")}, indent=2))''',
    '''results["two_gpus"] = pilot.two_gpu_report(ctx, results["best_damageformer"], CODE / "ours" / "src")
results["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
pilot.save(results, ctx)
print(json.dumps({k: v for k, v in results.items() if k != "train_sweep"}, indent=2))''',
]

DATA_PREP = [
    """# F2 · Veri hazırlama (BRIGHT v2.4: Türkiye + Noto)

**Kaggle'da nasıl çalıştırılır:** Accelerator **None** (CPU yeter, GPU kotası harcamaz), **Internet açık**, `GITHUB_TOKEN` Secret'ı bağlı. **Save Version → Save & Run All (Commit)**.

**Ne yapar** (`src/bright_al/dataset.py`):
1. Etiket zip'lerini indirir, MD5'lerini Zenodo v2.4 ile karşılaştırır, Türkiye ve Noto dosyalarını çıkarır.
2. Optik ve SAR görüntülerin yalnız Türkiye ve Noto karolarını Hugging Face aynasından aralıklı okumayla çeker; her dosyanın boyut ve CRC32'sini Zenodo v2.4 arşiv dizinine karşı doğrular.
3. Dört hazır modeli (Türkiye ve Noto için DamageFormer ve U-Net, zero-shot) Zenodo 15349462'den indirir, MD5'lerini doğrular.
4. Bütün karoları açıp biçimini kontrol eder, beklenen sayılarla karşılaştırır, `provenance.json` yazar.

**Bitince:** Output sekmesi → **Create Dataset** → Private.""",
    BOOTSTRAP.replace("__WORK__", "/kaggle/working/bright"),
    '''from bright_al.dataset import DatasetSpec, build

spec = DatasetSpec(expected_tiles={"turkey-earthquake": 1114, "noto-earthquake": 79},
                   expected_labels={"turkey-earthquake": 1001, "noto-earthquake": 70})
log = build(spec, WORK, Path("/tmp/bright_cache"), provenance_extra={"our_commit": our_commit})
print(json.dumps(log, indent=2))''',
]

RESUME = [
    """# F2 · Kaldığı yerden devam testi

Pilot notebook'un yazdığı checkpoint'ten eğitime başka bir Kaggle çalıştırmasında devam edilebildiğini doğrular.

**Kaggle'da:**
- Accelerator **GPU T4 x2**, Internet açık.
- **Add Input** → `bright-v24-turkey-noto` veri seti **ve** pilot notebook'un çıktısı (Notebook Output Files).
- `GITHUB_TOKEN` Secret'ı bağlı olsun.
- **Save & Run All (Commit)**.""",
    BOOTSTRAP.replace("__WORK__", "/kaggle/working/f2"),
    CONTEXT + '''
state = next(Path("/kaggle/input").rglob("resume_damageformer.pt"))
report = pilot.resume_report(ctx, state)
pilot.save(report, ctx, "resume_check.json")
print(json.dumps(report, indent=2))
assert report["ok"], "resume check failed"''',
]


P0_SMOKE = [
    """# P0 · Gerçek veriyle kısa deneme koşusu

Tek komutluk aktif öğrenme zincirinin (`python -m bright_al.run`) gerçek Türkiye verisi, gerçek DamageFormer modeli ve T4 ile ilk çalıştırması. Bilimsel sonuç üretmez; zincirin gerçek boyutta çalıştığını ve sürelerini gösterir.

**Kaggle'da nasıl çalıştırılır:**
- Accelerator **GPU T4 x2**, **Internet açık**.
- **Add Input** → Your Datasets → `bright-v24-turkey-noto`.
- **Add-ons → Secrets** → `GITHUB_TOKEN` bu notebook'a bağlı olsun.
- **Save Version → Save & Run All (Commit)**. Tahmini süre yaklaşık 35 dakika.

**Ne yapar:**
- Bütçe %0,5'ten %1'e (423 → 847 bina). Üç kol: rastgele, entropi, k-merkez. Tek sorgu turu, E = 1.
- Tur 0'ı bir kez eğitir ve test alanında fp32 ile değerlendirir.
- Her kol için: havuz geçişi (entropi ve k-merkez) → seçim → eğitim → değerlendirme.
- Sonuçlar `/kaggle/working/p0/runs/` altında: `experiments.csv`, tur başına sonuç ve test tahmin dosyaları.""",
    BOOTSTRAP.replace("__WORK__", "/kaggle/working/p0"),
    '''import torch, yaml
from bright_al import pilot
from bright_al.run import main

assert torch.cuda.is_available(), "select the GPU T4 x2 accelerator"
data = pilot.find_data_root()
cfg = {"experiment": "p0_smoke", "seed": 0, "arms": ["random", "entropy", "kcenter"], "epochs": 1, "rho": 0.0,
       "background": "include", "aggregation": "mean", "loss_class_weights": None,
       "budgets_pct": [0.5, 1.0],
       "workers": max(1, os.cpu_count() - 1), "checkpoint_every": 100,
       "paths": {"data": str(data), "bright_root": str(BRIGHT_ROOT),
                 "manifest": str(CODE / "ours" / "splits" / "split_manifest.csv"),
                 "init_checkpoint": str(data / "checkpoints" / "ckpt_DamageFormer_cross_event_zeroshot_turkey-earthquake.pth"),
                 "out": str(WORK / "runs")}}
(WORK / "p0_smoke.yaml").write_text(yaml.safe_dump(cfg))
t0 = time.time()
main(["--config", str(WORK / "p0_smoke.yaml"), "--repo", str(CODE / "ours")])
print(f"wall {time.time() - t0:.0f} s | peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")''',
]


def write(name: str, cells: list[str]) -> None:
    nb = nbf.v4.new_notebook(metadata=META, cells=[nbf.v4.new_markdown_cell(cells[0])]
                             + [nbf.v4.new_code_cell(c) for c in cells[1:]])
    for i, cell in enumerate(nb.cells):  # fixed ids: regenerating an unchanged notebook gives no diff
        cell.id = f"{name}-{i}"
    nbf.write(nb, HERE / f"{name}.ipynb")
    print("wrote", name)


P0_SOURCES_PREP = [
    """# P0 · Kaynak olaylar veri seti (BRIGHT v2.4)

Türkiye ve Noto dışındaki 9 olayın karoları: Bata, Beyrut, Kongo, Haiti, Hawaii, La Palma, Libya, Marshall, Fas. P1'de kaynak karışımı (ρ) ve RQ2 havuzları için. Mevcut `bright-v24-turkey-noto` veri setine dokunmaz; ayrı bir veri seti olur.

**Kaggle'da nasıl çalıştırılır:** Accelerator **None** (CPU yeter, GPU kotası harcamaz), **Internet açık**, `GITHUB_TOKEN` Secret'ı bağlı. **Save Version → Save & Run All (Commit)**. Süre yaklaşık 10 dakika (3 Kasım koşusu). Çıktı 11,8 GB açılmış hâliyle: optik ve SAR 9,24 GB, piksel etiketleri 2,31 GB, bina etiketleri 0,23 GB; indirilen zip'ler 6,7 GB.

**Ne yapar** (`src/bright_al/dataset.py`, F2'deki doğrulanmış yol):
1. Etiket zip'lerini indirir, MD5'lerini Zenodo v2.4 ile karşılaştırır, 9 olayın piksel ve bina etiketlerini çıkarır.
2. Optik ve SAR görüntüleri Hugging Face aynasından çeker; her dosyanın boyut ve CRC32'sini Zenodo v2.4 arşiv dizinine karşı doğrular.
3. Bütün karoları açıp biçimini kontrol eder; olay başına karo sayısını (toplam 2.202) ve bina etiketli karo sayısını (1.958) beklenenle karşılaştırır, `provenance.json` yazar.

**Bitince:** Output sekmesi → **Create Dataset** → adı `bright-v24-sources`, Private.""",
    BOOTSTRAP.replace("__WORK__", "/kaggle/working/bright_sources"),
    '''from bright_al.dataset import DatasetSpec, build
from bright_al.sources import EXPECTED_INSTANCE_LABELS, EXPECTED_TILES, SOURCE_EVENTS

spec = DatasetSpec(events=SOURCE_EVENTS, checkpoints={}, expected_tiles=dict(EXPECTED_TILES),
                   expected_labels=dict(EXPECTED_INSTANCE_LABELS))
log = build(spec, WORK, Path("/tmp/bright_cache"), provenance_extra={"our_commit": our_commit})
print(json.dumps({k: v for k, v in log.items() if k != "steps"}, indent=2))''',
]

P1_NOTO_AGGREGATION = [
    """# P1 · Noto: sıfır örnekli sağlama ve bina düzeyine aktarım kararı

Eğitim yok, yalnız tahmin. Noto'yu hiç görmemiş hazır modeller Noto karolarında çalıştırılır (protokol Bölüm 4).

**Kaggle'da nasıl çalıştırılır:**
- Accelerator **GPU T4 x2**, **Internet açık**.
- **Add Input** → Your Datasets → `bright-v24-turkey-noto`.
- **Add-ons → Secrets** → `GITHUB_TOKEN` bu notebook'a bağlı olsun.
- **Save Version → Save & Run All (Commit)**. Tahmini süre 10 dakikadan az.

**Ne yapar:**
1. **Sağlama:** Noto'nun piksel etiketli 79 karosunun hepsinde, makalenin yöntemiyle sıfır örnekli mIoU. Beklenen (BRIGHT Tablo 10): DamageFormer 36,37, U-Net 31,02. Tutarsa Noto modeli ve veri yolu doğrulanmış olur.
2. **Karar:** Bina etiketli 70 karodaki bütün binalarda (sıfır pikselliler hariç, yaklaşık 6.970) üç aktarım yöntemi: ortalama olasılık (varsayılan), çoğunluk oyu, sınıf ağırlıklı oy. Ölçüt bina düzeyi makro F1; bir seçenek varsayılanı en az 1 puan geçmezse varsayılan kalır.
- Sonuçlar `/kaggle/working/p1_noto_aggregation/` altında: `p1_noto_aggregation.json` ve bina başına tahminler.""",
    BOOTSTRAP.replace("__WORK__", "/kaggle/working/p1_noto_aggregation"),
    '''import torch
from bright_al import pilot
from bright_al.models import build, load_checkpoint
from bright_al.noto import EVENT, PAPER_MIOU, aggregation_report, vote_weights, zero_shot_miou
from bright_al.splits import SplitManifest
from bright_al.tiles import TileStore

assert torch.cuda.is_available(), "select the GPU T4 x2 accelerator"
device, workers = torch.device("cuda"), max(1, os.cpu_count() - 1)
data = pilot.find_data_root()
store = TileStore(data)
manifest = SplitManifest.load(CODE / "ours" / "splits" / "noto_split_manifest.csv")
weights = vote_weights(CODE / "ours" / "splits" / "source_pixel_counts.json")


def noto_unseen(arch: str, name: str) -> torch.nn.Module:
    model = build(arch, BRIGHT_ROOT)
    load_checkpoint(model, data / "checkpoints" / f"ckpt_{name}_cross_event_zeroshot_{EVENT}.pth")
    return model


t0 = time.time()
report = aggregation_report(noto_unseen("damageformer", "DamageFormer"), "damageformer", store, manifest, device,
                            weights, WORK, workers)
unet = zero_shot_miou(noto_unseen("unet", "UNet"), store, device, workers)
report["unet_check"] = {**unet, "paper_miou": PAPER_MIOU["unet"], "matches_paper": unet["miou_all_tiles"] == PAPER_MIOU["unet"]}
report.update(our_commit=our_commit, bright_commit=bright_commit, manifest_sha256=manifest.sha256,
              wall_seconds=round(time.time() - t0))
(WORK / "p1_noto_aggregation.json").write_text(json.dumps(report, indent=2))
print(f"zero-shot mIoU on {report['n_tiles']} Noto tiles: DamageFormer {report['miou_all_tiles']} (paper {report['paper_miou']}), "
      f"U-Net {unet['miou_all_tiles']} (paper {PAPER_MIOU['unet']})")
print(f"buildings: {report['n_buildings']} on {report['n_labelled_tiles']} tiles")
for m, s in report["scores"].items():
    print(f"  {m:9s} macro F1 {s['macro_f1']:.4f} | recall destroyed {s['recall_destroyed']:.4f} | confusion {s['confusion']}")
print("DECISION:", report["decision"])
print(json.dumps(report, indent=2))''',
]


def p1_noto_grid(seed: int) -> list[str]:
    """Noto proxy grid of one seed: 6 runs (E x rho) on the two GPUs of one Kaggle session."""
    return [
        f"""# P1 · Noto vekil hedef ızgarası, tohum {seed}

Eğitim miktarı E ∈ {{2, 5, 10}} × kaynak karışımı ρ ∈ {{0; 0,5}}: 6 koşu, yalnız rastgele seçim, 847 → 1.693 → 2.540 etiketli bina. Başlangıç modeli Noto'yu görmemiş DamageFormer. Karar üç tohumun (`s0`, `s1`, `s2`) sonuçlarıyla, protokol Bölüm 4'teki kuralla verilir.

**Kaggle'da nasıl çalıştırılır:**
- Accelerator **GPU T4 x2**, **Internet açık**.
- **Add Input** → Your Datasets → `bright-v24-turkey-noto` **ve** `bright-v24-sources` (ikisi de).
- **Add-ons → Secrets** → `GITHUB_TOKEN` bu notebook'a bağlı olsun.
- **Save Version → Save & Run All (Commit)**. Süre yaklaşık 6 saat (s0'da 5,79 saat ölçüldü); 11 saatte kendiliğinden durur, çıktı kaybolmaz.

**Ne yapar:**
- Önce eğitilmemiş modelin Noto testindeki bina sonuçlarını ölçer (kötüleşme kontrolünün çizgisi).
- Sonra 6 koşuyu iki GPU'ya dağıtır. Biten koşunun model ağırlıkları silinir, sonuçlar ve bina tahminleri kalır.
- Son olarak her koşunun test tahminlerinde üç aktarım yöntemini karşılaştırır (ek GPU yok).
- Sonuçlar `/kaggle/working/p1_noto_grid_s{seed}/` altında: `runs/experiments.csv`, `aggregation_table.csv`, `zero_shot_test.json`, koşu günlükleri `logs/`.""",
        BOOTSTRAP.replace("__WORK__", f"/kaggle/working/p1_noto_grid_s{seed}"),
        """import torch, yaml
from bright_al import pilot
from bright_al.aggregation import Aggregator
from bright_al.dataset import find_dataset
from bright_al.models import build, load_checkpoint
from bright_al.noto import (EVENT, PROXY_EPOCHS, PROXY_RHOS, aggregation_table, proxy_config, proxy_cost, vote_weights,
                            zero_shot_test)
from bright_al.run import load_index
from bright_al.runlog import rebuild_experiments
from bright_al.session import Job, run_jobs
from bright_al.sources import EXPECTED_TILES as SOURCE_EXPECTED
from bright_al.splits import SplitManifest
from bright_al.tiles import TileStore

SEED, AGGREGATION, DEADLINE_H = __SEED__, "mean", 11.0   # aggregation: P1 decision of 4 Nov
assert torch.cuda.device_count() == 2, "select the GPU T4 x2 accelerator"
data, sources, ours, runs = pilot.find_data_root(), find_dataset(dict(SOURCE_EXPECTED)), CODE / "ours", WORK / "runs"
manifest = SplitManifest.load(ours / "splits" / "noto_split_manifest.csv")
ckpt = data / "checkpoints" / f"ckpt_DamageFormer_cross_event_zeroshot_{EVENT}.pth"
paths = {"data": str(data), "bright_root": str(BRIGHT_ROOT), "manifest": str(ours / "splits" / "noto_split_manifest.csv"),
         "init_checkpoint": str(ckpt), "out": str(runs), "source_tiles": str(ours / "splits" / "source_tiles.txt"),
         "source_data": str(sources)}
load_index(manifest, TileStore(data), runs)          # build the building-index cache once, before two runs need it

model = build("damageformer", BRIGHT_ROOT)
load_checkpoint(model, ckpt)
baseline = zero_shot_test(model, TileStore(data), manifest, torch.device("cuda"), Aggregator(AGGREGATION))
(WORK / "zero_shot_test.json").write_text(json.dumps(baseline, indent=2))
del model
torch.cuda.empty_cache()
print("zero-shot on the Noto test:", {k: baseline[k] for k in ("recall_destroyed", "macro_f1", "n_buildings")})

os.environ["PYTHONPATH"] = str(ours / "src")          # the runs are child processes
workers, jobs = max(1, os.cpu_count() // 2), []
for e in PROXY_EPOCHS:
    for rho in PROXY_RHOS:
        cfg = proxy_config(SEED, e, rho, paths, aggregation=AGGREGATION, workers=workers)
        path = WORK / "configs" / f"{cfg['experiment']}_s{SEED}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(cfg))
        jobs.append(Job(path.stem, (sys.executable, "-m", "bright_al.run", "--config", str(path), "--cleanup",
                                    "--repo", str(ours)), proxy_cost(cfg)))
t0 = time.time()
status = run_jobs(jobs, [0, 1], DEADLINE_H * 3600, WORK / "logs")
print(json.dumps(status, indent=2), f"| wall {(time.time() - t0) / 3600:.2f} h")
frame = rebuild_experiments(runs)                     # the runs have ended: complete and race-free
print(frame[["run_id", "round", "n_labelled", "recall_destroyed", "macro_f1", "destroyed_in_labelled",
             "train_seconds"]].to_string(index=False))
print("model states left:", sorted(p.relative_to(runs).as_posix() for p in runs.rglob("*.pt")))
table = aggregation_table(runs, vote_weights(ours / "splits" / "source_pixel_counts.json"))
table.to_csv(WORK / "aggregation_table.csv", index=False)
print(table.drop(columns=["background", "loss_weighted"]).round(4).to_string(index=False))""".replace("__SEED__", str(seed)),
    ]


P1_NOTO_BACKGROUND = [
    """# P1 · Noto: arka plan pikselleri kararı

Izgarada seçilen ayarla (E = 2, ρ = 0,5, ağırlıklı oy) hedef olay karolarındaki arka plan pikselleri kayıp dışında bırakılır: 3 koşu (tohum 0, 1, 2). Varsayılanın ("kayba dahil") sonuçları ızgaradan gelir, yeniden koşulmaz. Karar protokol Bölüm 4'teki 2 puan kuralıyla verilir.

**Kaggle'da nasıl çalıştırılır:**
- Accelerator **GPU T4 x2**, **Internet açık**.
- **Add Input** → Your Datasets → `bright-v24-turkey-noto` **ve** `bright-v24-sources` (ikisi de).
- **Add-ons → Secrets** → `GITHUB_TOKEN` bu notebook'a bağlı olsun.
- **Save Version → Save & Run All (Commit)**. Süre yaklaşık 1,5–2 saat (ızgarada bu ayarın bir koşusu 0,7–0,8 saat sürdü); 11 saatte kendiliğinden durur, çıktı kaybolmaz.

**Ne yapar:**
- Eğitilmemiş modelin Noto testindeki bina sonuçlarını ölçer ve bina tahminlerini kaydeder.
- 3 koşuyu iki GPU'ya dağıtır. Biten koşunun model ağırlıkları silinir, sonuçlar ve bina tahminleri kalır.
- Her koşu, etiketli karolardaki açılmış ve hiç açılmamış binaları ayrı ayrı ölçer (genelleme tanısı).
- Sonuçlar `/kaggle/working/p1_noto_background/` altında: `runs/experiments.csv`, `aggregation_table.csv`, `zero_shot_test.json`, `zero_shot_test_buildings.csv`, koşu günlükleri `logs/`.""",
    BOOTSTRAP.replace("__WORK__", "/kaggle/working/p1_noto_background"),
    """import torch, yaml
from bright_al import pilot
from bright_al.aggregation import Aggregator
from bright_al.dataset import find_dataset
from bright_al.models import build, load_checkpoint
from bright_al.noto import EVENT, PROXY_SEEDS, aggregation_table, proxy_config, proxy_cost, vote_weights, zero_shot_test
from bright_al.run import load_index
from bright_al.runlog import rebuild_experiments
from bright_al.session import Job, run_jobs
from bright_al.sources import EXPECTED_TILES as SOURCE_EXPECTED
from bright_al.splits import SplitManifest
from bright_al.tiles import TileStore

EPOCHS, RHO, AGGREGATION, DEADLINE_H = 2, 0.5, "weighted", 11.0   # P1 grid decision of 7 Nov
assert torch.cuda.device_count() == 2, "select the GPU T4 x2 accelerator"
data, sources, ours, runs = pilot.find_data_root(), find_dataset(dict(SOURCE_EXPECTED)), CODE / "ours", WORK / "runs"
manifest = SplitManifest.load(ours / "splits" / "noto_split_manifest.csv")
weights = vote_weights(ours / "splits" / "source_pixel_counts.json")
ckpt = data / "checkpoints" / f"ckpt_DamageFormer_cross_event_zeroshot_{EVENT}.pth"
paths = {"data": str(data), "bright_root": str(BRIGHT_ROOT), "manifest": str(ours / "splits" / "noto_split_manifest.csv"),
         "init_checkpoint": str(ckpt), "out": str(runs), "source_tiles": str(ours / "splits" / "source_tiles.txt"),
         "source_data": str(sources)}
load_index(manifest, TileStore(data), runs)          # build the building-index cache once, before two runs need it

model = build("damageformer", BRIGHT_ROOT)
load_checkpoint(model, ckpt)
baseline = zero_shot_test(model, TileStore(data), manifest, torch.device("cuda"), Aggregator(AGGREGATION, weights),
                          predictions_csv=WORK / "zero_shot_test_buildings.csv")
(WORK / "zero_shot_test.json").write_text(json.dumps(baseline, indent=2))
del model
torch.cuda.empty_cache()
print("zero-shot on the Noto test:", {k: baseline[k] for k in ("recall_destroyed", "macro_f1", "n_buildings")})

os.environ["PYTHONPATH"] = str(ours / "src")          # the runs are child processes
workers, jobs = max(1, os.cpu_count() // 2), []
for seed in PROXY_SEEDS:
    cfg = proxy_config(seed, EPOCHS, RHO, paths, aggregation=AGGREGATION, class_weights=list(weights), background="ignore", workers=workers)
    path = WORK / "configs" / f"{cfg['experiment']}_s{seed}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg))
    jobs.append(Job(path.stem, (sys.executable, "-m", "bright_al.run", "--config", str(path), "--cleanup",
                                "--repo", str(ours)), proxy_cost(cfg)))
t0 = time.time()
status = run_jobs(jobs, [0, 1], DEADLINE_H * 3600, WORK / "logs")
print(json.dumps(status, indent=2), f"| wall {(time.time() - t0) / 3600:.2f} h")
frame = rebuild_experiments(runs)                     # the runs have ended: complete and race-free
print(frame[["run_id", "round", "recall_destroyed", "macro_f1", "labelled_macro_f1", "unopened_macro_f1",
             "unopened_recall_destroyed", "train_seconds"]].to_string(index=False))
print("model states left:", sorted(p.relative_to(runs).as_posix() for p in runs.rglob("*.pt")))
table = aggregation_table(runs, weights)
table.to_csv(WORK / "aggregation_table.csv", index=False)
print(table.drop(columns=["loss_weighted"]).round(4).to_string(index=False))""",
]


P1_NOTO_LOSS = [
    """# P1 · Noto: kayıpta sınıf ağırlığı kararı

Seçilen ayarlarla (E = 2, ρ = 0,5, arka plan kayba dahil, ağırlıklı oy) hasar CE kaybına sınıf ağırlığı eklenir: ters karekök sıklık, (arka plan, hasarsız, hasarlı, yıkılmış) = (0,750; 2,738; 10,660; 6,644). 3 koşu (tohum 0, 1, 2). Varsayılanın (ağırlıksız) sonuçları ızgaradan gelir, yeniden koşulmaz. Karar protokol Bölüm 4'teki 2 puan kuralıyla verilir.

**Kaggle'da nasıl çalıştırılır:**
- Accelerator **GPU T4 x2**, **Internet açık**.
- **Add Input** → Your Datasets → `bright-v24-turkey-noto` **ve** `bright-v24-sources` (ikisi de).
- **Add-ons → Secrets** → `GITHUB_TOKEN` bu notebook'a bağlı olsun.
- **Save Version → Save & Run All (Commit)**. Süre yaklaşık 1,5–2 saat (arka plan koşusu 1,53 saat sürdü); 11 saatte kendiliğinden durur, çıktı kaybolmaz.

**Ne yapar:**
- 3 koşuyu iki GPU'ya dağıtır. Biten koşunun model ağırlıkları silinir, sonuçlar ve bina tahminleri kalır.
- Her koşu, etiketli karolardaki açılmış ve hiç açılmamış binaları ayrı ayrı ölçer; genelleme tanısı "kayba dahil" ayarında da görülür.
- Sonuçlar `/kaggle/working/p1_noto_loss/` altında: `runs/experiments.csv`, `aggregation_table.csv`, koşu günlükleri `logs/`.""",
    BOOTSTRAP.replace("__WORK__", "/kaggle/working/p1_noto_loss"),
    """import torch, yaml
from bright_al import pilot
from bright_al.dataset import find_dataset
from bright_al.models import inverse_sqrt_frequency_weights
from bright_al.noto import EVENT, PROXY_SEEDS, aggregation_table, proxy_config, proxy_cost, vote_weights
from bright_al.run import load_index
from bright_al.runlog import rebuild_experiments
from bright_al.session import Job, run_jobs
from bright_al.sources import EXPECTED_TILES as SOURCE_EXPECTED
from bright_al.splits import SplitManifest
from bright_al.tiles import TileStore

EPOCHS, RHO, BACKGROUND, AGGREGATION, DEADLINE_H = 2, 0.5, "include", "weighted", 11.0   # P1 decisions of 7 Nov
assert torch.cuda.device_count() == 2, "select the GPU T4 x2 accelerator"
data, sources, ours, runs = pilot.find_data_root(), find_dataset(dict(SOURCE_EXPECTED)), CODE / "ours", WORK / "runs"
manifest = SplitManifest.load(ours / "splits" / "noto_split_manifest.csv")
weights = vote_weights(ours / "splits" / "source_pixel_counts.json")
counts = json.loads((ours / "splits" / "source_pixel_counts.json").read_text(encoding="utf-8"))["pixel_counts"]
loss_weights = inverse_sqrt_frequency_weights(counts)
assert [round(w, 3) for w in loss_weights] == [0.75, 2.738, 10.66, 6.644], loss_weights   # protocol section 4
ckpt = data / "checkpoints" / f"ckpt_DamageFormer_cross_event_zeroshot_{EVENT}.pth"
paths = {"data": str(data), "bright_root": str(BRIGHT_ROOT), "manifest": str(ours / "splits" / "noto_split_manifest.csv"),
         "init_checkpoint": str(ckpt), "out": str(runs), "source_tiles": str(ours / "splits" / "source_tiles.txt"),
         "source_data": str(sources)}
load_index(manifest, TileStore(data), runs)          # build the building-index cache once, before two runs need it

os.environ["PYTHONPATH"] = str(ours / "src")          # the runs are child processes
workers, jobs = max(1, os.cpu_count() // 2), []
for seed in PROXY_SEEDS:
    cfg = proxy_config(seed, EPOCHS, RHO, paths, aggregation=AGGREGATION, class_weights=list(weights), background=BACKGROUND,
                       loss_class_weights=loss_weights, workers=workers)
    path = WORK / "configs" / f"{cfg['experiment']}_s{seed}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg))
    jobs.append(Job(path.stem, (sys.executable, "-m", "bright_al.run", "--config", str(path), "--cleanup",
                                "--repo", str(ours)), proxy_cost(cfg)))
t0 = time.time()
status = run_jobs(jobs, [0, 1], DEADLINE_H * 3600, WORK / "logs")
print(json.dumps(status, indent=2), f"| wall {(time.time() - t0) / 3600:.2f} h")
frame = rebuild_experiments(runs)                     # the runs have ended: complete and race-free
print(frame[["run_id", "round", "recall_destroyed", "macro_f1", "labelled_macro_f1", "unopened_macro_f1",
             "unopened_recall_destroyed", "train_seconds"]].to_string(index=False))
print("model states left:", sorted(p.relative_to(runs).as_posix() for p in runs.rglob("*.pt")))
table = aggregation_table(runs, weights)
table.to_csv(WORK / "aggregation_table.csv", index=False)
print(table.drop(columns=["background"]).round(4).to_string(index=False))""",
]


P1_NOTO_LR = [
    """# P1 · Noto: öğrenme oranı (altıncı ayar)

Genelleme tanısı ezber gösterdiği için protokoldeki koşullu deneme: öğrenme oranı 1e-4 (varsayılan, BRIGHT) yerine 1e-5. Diğer bütün ayarlar seçilenler: E = 2, ρ = 0,5, arka plan kayba dahil, kayıpta sınıf ağırlığı yok, ağırlıklı oy. 3 koşu (tohum 0, 1, 2). Varsayılanın sonuçları ızgaradan gelir, yeniden koşulmaz. Karar protokol Bölüm 4'teki 2 puan kuralıyla verilir; kötüleşme kontrolü de yapılır.

**Kaggle'da nasıl çalıştırılır:**
- Accelerator **GPU T4 x2**, **Internet açık**.
- **Add Input** → Your Datasets → `bright-v24-turkey-noto` **ve** `bright-v24-sources` (ikisi de).
- **Add-ons → Secrets** → `GITHUB_TOKEN` bu notebook'a bağlı olsun.
- **Save Version → Save & Run All (Commit)**. Süre yaklaşık 1,5–2 saat (kayıp ağırlığı koşusu 1,44 saat sürdü); 11 saatte kendiliğinden durur, çıktı kaybolmaz.

**Ne yapar:**
- 3 koşuyu iki GPU'ya dağıtır. Biten koşunun model ağırlıkları silinir, sonuçlar ve bina tahminleri kalır.
- Her koşu, etiketli karolardaki açılmış ve hiç açılmamış binaları ayrı ayrı ölçer; genelleme tanısı "kayba dahil" ayarında da görülür.
- Sonuçlar `/kaggle/working/p1_noto_lr/` altında: `runs/experiments.csv`, `aggregation_table.csv`, koşu günlükleri `logs/`.""",
    BOOTSTRAP.replace("__WORK__", "/kaggle/working/p1_noto_lr"),
    """import torch, yaml
from bright_al import pilot
from bright_al.dataset import find_dataset
from bright_al.noto import EVENT, PROXY_SEEDS, aggregation_table, proxy_config, proxy_cost, vote_weights
from bright_al.run import load_index
from bright_al.runlog import rebuild_experiments
from bright_al.session import Job, run_jobs
from bright_al.sources import EXPECTED_TILES as SOURCE_EXPECTED
from bright_al.splits import SplitManifest
from bright_al.tiles import TileStore

EPOCHS, RHO, BACKGROUND, AGGREGATION, LR, DEADLINE_H = 2, 0.5, "include", "weighted", 1e-5, 11.0   # P1 decisions of 7-8 Nov
assert torch.cuda.device_count() == 2, "select the GPU T4 x2 accelerator"
data, sources, ours, runs = pilot.find_data_root(), find_dataset(dict(SOURCE_EXPECTED)), CODE / "ours", WORK / "runs"
manifest = SplitManifest.load(ours / "splits" / "noto_split_manifest.csv")
weights = vote_weights(ours / "splits" / "source_pixel_counts.json")
ckpt = data / "checkpoints" / f"ckpt_DamageFormer_cross_event_zeroshot_{EVENT}.pth"
paths = {"data": str(data), "bright_root": str(BRIGHT_ROOT), "manifest": str(ours / "splits" / "noto_split_manifest.csv"),
         "init_checkpoint": str(ckpt), "out": str(runs), "source_tiles": str(ours / "splits" / "source_tiles.txt"),
         "source_data": str(sources)}
load_index(manifest, TileStore(data), runs)          # build the building-index cache once, before two runs need it

os.environ["PYTHONPATH"] = str(ours / "src")          # the runs are child processes
workers, jobs = max(1, os.cpu_count() // 2), []
for seed in PROXY_SEEDS:
    cfg = proxy_config(seed, EPOCHS, RHO, paths, aggregation=AGGREGATION, class_weights=list(weights), background=BACKGROUND,
                       lr=LR, workers=workers)
    path = WORK / "configs" / f"{cfg['experiment']}_s{seed}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg))
    jobs.append(Job(path.stem, (sys.executable, "-m", "bright_al.run", "--config", str(path), "--cleanup",
                                "--repo", str(ours)), proxy_cost(cfg)))
t0 = time.time()
status = run_jobs(jobs, [0, 1], DEADLINE_H * 3600, WORK / "logs")
print(json.dumps(status, indent=2), f"| wall {(time.time() - t0) / 3600:.2f} h")
frame = rebuild_experiments(runs)                     # the runs have ended: complete and race-free
print(frame[["run_id", "round", "recall_destroyed", "macro_f1", "labelled_macro_f1", "unopened_macro_f1",
             "unopened_recall_destroyed", "train_seconds"]].to_string(index=False))
print("model states left:", sorted(p.relative_to(runs).as_posix() for p in runs.rglob("*.pt")))
table = aggregation_table(runs, weights)
table.to_csv(WORK / "aggregation_table.csv", index=False)
print(table.drop(columns=["background"]).round(4).to_string(index=False))""",
]


P1_NOTO_FROZEN = [
    """# P1 · Noto: donmuş özellik testi

Noto'yu görmemiş hazır DamageFormer hiç eğitilmez. Her binanın özelliği çıkarılır, etiketli binalar üzerinde lojistik regresyon eğitilir, Noto testinde ölçülür. Karar protokol Bölüm 4'teki kuralla verilir: 3. turda, 3 tohum ortalaması yıkılmış AUC ≥ 0,70 ise özellikler ayırıyordur.

**Kaggle'da nasıl çalıştırılır:**
- Accelerator **GPU T4 x2**, **Internet açık**.
- **Add Input** → Your Datasets → `bright-v24-turkey-noto`.
- **Add-ons → Secrets** → `GITHUB_TOKEN` bu notebook'a bağlı olsun.
- **Save Version → Save & Run All (Commit)**. Tahmini süre 15 dakikadan az.

**Ne yapar:**
- 29 havuz ve 14 test karosunda bina özelliklerini çıkarır (`fusion_layer_3`).
- 3 tohum × 3 tur etiketli küme × 4 C değeriyle sınıflandırıcı eğitir; C = 1 dışındakiler yalnız duyarlılık içindir.
- Karıştırılmış etiketle kontrol yapar: AUC 0,5 civarında olmalı.
- Sonuçlar `/kaggle/working/p1_noto_frozen/` altında: `frozen_test.csv`, `frozen_test.json`, `frozen_features.npy`, bina dizini.""",
    BOOTSTRAP.replace("__WORK__", "/kaggle/working/p1_noto_frozen"),
    """import numpy as np
import torch
from bright_al import pilot
from bright_al.frozen import building_features, decide_frozen, frozen_table
from bright_al.models import build, load_checkpoint
from bright_al.noto import EVENT
from bright_al.run import load_index
from bright_al.splits import SplitManifest
from bright_al.tiles import TileStore

assert torch.cuda.is_available(), "select the GPU T4 x2 accelerator"
device, workers = torch.device("cuda"), max(1, os.cpu_count() - 1)
data, ours = pilot.find_data_root(), CODE / "ours"
manifest = SplitManifest.load(ours / "splits" / "noto_split_manifest.csv")
store = TileStore(data)
index = load_index(manifest, store, WORK)
model = build("damageformer", BRIGHT_ROOT)
load_checkpoint(model, data / "checkpoints" / f"ckpt_DamageFormer_cross_event_zeroshot_{EVENT}.pth")

t0 = time.time()
features = building_features(model, store, index, device, workers)
np.save(WORK / "frozen_features.npy", features)
print(f"features {features.shape} in {time.time() - t0:.0f} s")
table = frozen_table(index, features)
table.to_csv(WORK / "frozen_test.csv", index=False)
decision = decide_frozen(table)
(WORK / "frozen_test.json").write_text(json.dumps({**decision, "our_commit": our_commit, "bright_commit": bright_commit,
                                                   "manifest_sha256": manifest.sha256, "wall_seconds": round(time.time() - t0)}, indent=2))
print(table.round(4).to_string(index=False))
print("control mean AUC (expected near 0.5):", round(float(table[table.control].auc_destroyed.mean()), 4))
print("DECISION:", decision)""",
]


SESSION_PIN = '''SESSION, SESSION_T0, SESSION_FILE = __SESSION__, time.time(), "__SESSION_FILE__"
PREVIOUS = sorted(Path("/kaggle/input").rglob(SESSION_FILE))   # the previous session's output, when attached
assert len(PREVIOUS) == (SESSION > 1), (f"session {SESSION}: " + ("attach no notebook output" if SESSION == 1 else
                                        f"attach exactly one notebook output, session {SESSION - 1}'s") + f"; found {PREVIOUS}")
OUR_REF = json.loads(PREVIOUS[0].read_text())["our_commit"] if PREVIOUS else "main"   # every session runs session 1's code'''
UPPER_BOUND_PIN = SESSION_PIN.replace("__SESSION_FILE__", "upper_bound_session.json")

# Resumes the previous session's output and records this session; every session must run session 1's code.
SESSION_LOG = """if PREVIOUS:                                          # the previous session's outputs, copied back to be resumed
    shutil.copytree(PREVIOUS[0].parent, WORK, dirs_exist_ok=True)
    print("copied the previous session from", PREVIOUS[0].parent)
log_file = WORK / SESSION_FILE
log = json.loads(log_file.read_text()) if log_file.exists() else {"our_commit": our_commit, "sessions": []}
assert log["our_commit"] == our_commit, "every session must run session 1's code"
assert len(log["sessions"]) == SESSION - 1, f"session {SESSION} needs session {SESSION - 1}'s output, got one after {len(log['sessions'])} sessions"
session = {"n": len(log["sessions"]) + 1, "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
log["sessions"].append(session)
log_file.write_text(json.dumps(log, indent=2))        # written first, so the next session finds it even after a crash"""

UPPER_BOUND_SESSIONS = 3   # estimate; the log says when one more is needed


def p1_upper_bound(n: int) -> list[str]:
    """Session n of the upper bound: session 1 starts the runs, every later one resumes the previous session's output."""
    inputs = ("`bright-v24-turkey-noto` **ve** `bright-v24-sources`" if n == 1 else
              f"`bright-v24-turkey-noto`, `bright-v24-sources` **ve** Your Work → Notebooks → **{n - 1}. oturumun notebook'u** (yalnız o)")
    return [
        f"""# P1 · Üst sınır, {n}. oturum: bütün havuzla ince ayar (Türkiye)

Protokol Bölüm 7. Aday havuzundaki 84.668 binanın hepsinin etiketi açılır; 3 epoch, yani 254.004 eğitim örneği (aktif öğrenme turlarındaki gibi yarısı kaynak olay karolarından, ρ = 0,5). 3 tohum (0, 1, 2). Ayarlar Noto'da dondurulanlar: öğrenme oranı 1e-5, arka plan kayba dahil, kayıpta sınıf ağırlığı yok, bina tahmini ağırlıklı oyla. Her epoch sonunda test sonucu yalnız kayıt için tutulur; üst sınır 3. epoch sonundaki modeldir. 1. oturum alt sınırı da (eğitilmemiş model) test binalarında ölçer.

**Süre:** Tohum başına yaklaşık 20 saat eğitim (iki koşu yan yana) ve 45 dakika değerlendirme. Toplam yaklaşık {UPPER_BOUND_SESSIONS} oturum ve 31 kota saati; haftalık kota 30 saat olduğu için iki haftaya yayılır. Her oturum 11 saatte kendiliğinden durur, çıktı kaybolmaz.

**Kaggle'da nasıl çalıştırılır:**
- Accelerator **GPU T4 x2**, **Internet açık**.
- **Add Input** → {inputs}.
- **Add-ons → Secrets** → `GITHUB_TOKEN` bu notebook'a bağlı olsun.
- **Save Version → Save & Run All (Commit)**.
- Yanlış ya da eksik girdi eklenirse notebook ilk hücrede durur, kota harcamaz.

**Ne yapar:**
- {"Koşuları başlatır." if n == 1 else f"{n - 1}. oturumun çıktısını kopyalar, 1. oturumdaki kod sürümünü (commit) çeker ve kaldığı yerden devam eder. Ayarı ya da kodu farklı bir devam reddedilir."}
- Günlüğün sonundaki `NEXT SESSION NEEDED` satırı bir sonraki oturumun gerekip gerekmediğini söyler.
- Çıktı `/kaggle/working/p1_upper_bound/` altında: `runs/experiments.csv`, her tohum için epoch başına test ve eğitim kümesi tahminleri, son modelin ağırlıkları (`model_final.pth`, RQ3 ve harita için), `zero_shot_test.json`, `zero_shot_test_buildings.csv`, oturum günlüğü `upper_bound_session.json`, koşu günlükleri `logs/`.""",
        BOOTSTRAP.replace("__WORK__", "/kaggle/working/p1_upper_bound").replace(
            'OUR_REF = "main"  # the resolved commit is logged below', UPPER_BOUND_PIN.replace("__SESSION__", str(n))),
        P1_UPPER_BOUND_RUN,
    ]


P1_UPPER_BOUND_RUN = """import datetime
import torch, yaml
from bright_al import pilot
from bright_al.aggregation import Aggregator
from bright_al.config import RunConfig
from bright_al.dataset import find_dataset
from bright_al.models import build, load_checkpoint
from bright_al.noto import vote_weights, zero_shot_test
from bright_al.run import load_index
from bright_al.runlog import rebuild_experiments
from bright_al.session import Job, run_jobs
from bright_al.sources import EXPECTED_TILES as SOURCE_EXPECTED
from bright_al.splits import POOL, SplitManifest
from bright_al.tiles import TileStore
from bright_al.upper_bound import EPOCHS, SEEDS, remaining_samples, upper_bound_config

SESSION_H = 11.0          # Kaggle stops a session at 12 h; runs stop in time and resume in the next session
assert torch.cuda.device_count() == 2, "select the GPU T4 x2 accelerator"
__SESSION_LOG__

data, sources, ours, runs = pilot.find_data_root(), find_dataset(dict(SOURCE_EXPECTED)), CODE / "ours", WORK / "runs"
manifest = SplitManifest.load(ours / "splits" / "split_manifest.csv")
weights = vote_weights(ours / "splits" / "source_pixel_counts.json")
ckpt = data / "checkpoints" / "ckpt_DamageFormer_cross_event_zeroshot_turkey-earthquake.pth"
paths = {"data": str(data), "bright_root": str(BRIGHT_ROOT), "manifest": str(ours / "splits" / "split_manifest.csv"),
         "init_checkpoint": str(ckpt), "out": str(runs), "source_tiles": str(ours / "splits" / "source_tiles.txt"),
         "source_data": str(sources)}
store = TileStore(data)
n_pool = len(load_index(manifest, store, runs).ids(POOL))   # builds the index cache once, before the runs need it
assert n_pool == 84_668, n_pool

if not (WORK / "zero_shot_test.json").exists():       # lower bound: the untrained model, measured once
    model = build("damageformer", BRIGHT_ROOT)
    load_checkpoint(model, ckpt)
    baseline = zero_shot_test(model, store, manifest, torch.device("cuda"), Aggregator("weighted", weights),
                              workers=max(1, os.cpu_count() - 1), predictions_csv=WORK / "zero_shot_test_buildings.csv")
    (WORK / "zero_shot_test.json").write_text(json.dumps(baseline, indent=2))
    del model
    torch.cuda.empty_cache()
print("lower bound (zero-shot, weighted vote):", {k: v for k, v in json.loads((WORK / "zero_shot_test.json").read_text()).items()
                                                   if k in ("recall_destroyed", "recall_damaged", "macro_f1", "n_buildings")})

os.environ["PYTHONPATH"] = str(ours / "src")          # the runs are child processes
workers, jobs, run_dirs = max(1, os.cpu_count() // 2), [], {}
for seed in SEEDS:
    cfg = upper_bound_config(seed, paths, weights, workers)
    batch = RunConfig.from_dict(cfg).batch
    path = WORK / "configs" / f"{cfg['experiment']}_s{seed}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg))
    run_dirs[seed] = runs / path.stem
    left = remaining_samples(run_dirs[seed], EPOCHS, n_pool, batch)
    print(f"seed {seed}: {left} training samples left")
    if left:
        jobs.append(Job(path.stem, (sys.executable, "-m", "bright_al.run", "--config", str(path), "--upper-bound",
                                    "--cleanup", "--repo", str(ours)), left))
budget = SESSION_H * 3600 - (time.time() - SESSION_T0)
status = run_jobs(jobs, [0, 1], budget, WORK / "logs" / f"session{session['n']}") if jobs else {}
session.update(status=status, wall_h=round((time.time() - SESSION_T0) / 3600, 2))
log_file.write_text(json.dumps(log, indent=2))
print(json.dumps(status, indent=2), f"| session wall {session['wall_h']} h")

frame = rebuild_experiments(runs)                     # the runs have ended: complete and race-free
print(frame[["run_id", "round", "recall_destroyed", "recall_damaged", "macro_f1", "miou_test", "labelled_macro_f1",
             "train_seconds", "labelled_eval_seconds"]].to_string(index=False))
print("model files:", {p.relative_to(runs).as_posix(): f"{p.stat().st_size / 1e9:.2f} GB" for p in sorted(runs.rglob("*.pt*"))})
left = {seed: remaining_samples(d, EPOCHS, n_pool, batch) for seed, d in run_dirs.items()}
print("training samples left per seed:", left)
print("NEXT SESSION NEEDED:", f"yes, session {SESSION + 1}" if any(left.values()) else "no")""".replace(
    "__SESSION_LOG__", SESSION_LOG)


P3_CORE_COMMIT = "dfb791623370e1f6efb27d654cb2ff57cf273ceb"   # seeds 1-2 ran here; seeds 3-4 (G1) run the same code
P3_SESSIONS = 1   # estimate: one seed took 5.3 h (29 Nov), two seeds side by side about 8 h; the log says when one more is needed


def p3_core(seeds: tuple[int, ...], n: int, ref: str = "main") -> list[str]:
    """Session n of the P3 core experiment for one or more seeds: their rounds 0 side by side, then every arm of
    every seed spread over both GPUs. p3_core_s0_1.ipynb ran at c1e3779 (seed 0 alone) and is kept as it ran."""
    tag = "s" + "".join(map(str, seeds))
    inputs = ("`bright-v24-turkey-noto` **ve** `bright-v24-sources`" if n == 1 else
              f"`bright-v24-turkey-noto`, `bright-v24-sources` **ve** Your Work → Notebooks → **{n - 1}. oturumun notebook'u** (yalnız o)")
    names = ", ".join(map(str, seeds))
    return [
        f"""# P3 · Ana deney, tohum {names}, {n}. oturum: üç kol, %1'den %5'e (Türkiye)

Protokol Bölüm 5 ve 6. Her tohumda havuzdan rastgele 847 bina (%1) ile ortak tur 0; sonra rastgele, entropi ve k-center kolları her turda sorgu kadar bina seçer: 847 → 1.693 → 2.540 → 3.387 → 4.233 etiketli bina (%5). Ayarlar Noto'da dondurulanlar: E = 2, ρ = 0,5, öğrenme oranı 1e-5, arka plan kayba dahil, kayıpta sınıf ağırlığı yok, bina tahmini ağırlıklı oyla. Sorgu tohumu s, eğitim tohumu 100 + s (s ∈ {{{names}}}).

**Süre:** Tohum 0 tek başına 5,3 saat sürdü (29 Kasım). {len(seeds)} tohum yan yana tahminen {"~8" if len(seeds) == 2 else "5–6"} saat: tur 0'lar iki GPU'da birlikte, sonra {3 * len(seeds)} kol iki GPU'ya dengeli dağılır. 11 saatte kendiliğinden durur, çıktı kaybolmaz.

**Kaggle'da nasıl çalıştırılır:**
- Accelerator **GPU T4 x2**, **Internet açık**.
- **Add Input** → {inputs}.
- **Add-ons → Secrets** → `GITHUB_TOKEN` bu notebook'a bağlı olsun.
- **Save Version → Save & Run All (Commit)**.
- Yanlış ya da eksik girdi eklenirse notebook ilk hücrede durur, kota harcamaz.

**Ne yapar:**
- {"Koşuyu başlatır." if n == 1 else f"{n - 1}. oturumun çıktısını kopyalar, 1. oturumdaki kod sürümünü çeker ve kaldığı yerden devam eder."}
- Tohumların tur 0'larını yan yana eğitir; sonra bütün kolları iki GPU'ya dağıtır. Model durumları silinmez (bir tohumun kolları aynı klasörü kullanır).
- Tohum başına sonuç tablosu, soğuk başlangıç tetikleri (T1, T2) ve günlüğün sonunda `NEXT SESSION NEEDED`.
- Çıktı `/kaggle/working/p3_core_{tag}/` altında: `runs/experiments.csv`, her tohum ve tur için seçilen binalar, test tahminleri ve sonuçlar, oturum günlüğü `p3_session.json`, koşu günlükleri `logs/`.""",
        BOOTSTRAP.replace("__WORK__", f"/kaggle/working/p3_core_{tag}").replace(
            'OUR_REF = "main"  # the resolved commit is logged below',
            SESSION_PIN.replace("__SESSION_FILE__", "p3_session.json").replace("__SESSION__", str(n))
            .replace('else "main"', f'else "{ref}"')),
        P3_RUN.replace("__SEEDS__", repr(tuple(seeds))),
    ]


P3_RUN = """import datetime
import torch, yaml
from bright_al import pilot
from bright_al.config import RunConfig
from bright_al.dataset import find_dataset
from bright_al.noto import vote_weights
from bright_al.p3 import arm_cost, cold_start, p3_config
from bright_al.run import load_index
from bright_al.runlog import rebuild_experiments
from bright_al.session import Job, run_jobs
from bright_al.sources import EXPECTED_TILES as SOURCE_EXPECTED
from bright_al.splits import POOL, SplitManifest
from bright_al.tiles import TileStore

SEEDS, SESSION_H = __SEEDS__, 11.0   # Kaggle stops a session at 12 h; runs stop in time and resume in the next session
assert torch.cuda.device_count() == 2, "select the GPU T4 x2 accelerator"
__SESSION_LOG__

data, sources, ours, runs = pilot.find_data_root(), find_dataset(dict(SOURCE_EXPECTED)), CODE / "ours", WORK / "runs"
manifest = SplitManifest.load(ours / "splits" / "split_manifest.csv")
paths = {"data": str(data), "bright_root": str(BRIGHT_ROOT), "manifest": str(ours / "splits" / "split_manifest.csv"),
         "init_checkpoint": str(data / "checkpoints" / "ckpt_DamageFormer_cross_event_zeroshot_turkey-earthquake.pth"),
         "out": str(runs), "source_tiles": str(ours / "splits" / "source_tiles.txt"), "source_data": str(sources)}
n_pool = len(load_index(manifest, TileStore(data), runs).ids(POOL))   # builds the index cache once, before the runs
assert n_pool == 84_668, n_pool

os.environ["PYTHONPATH"] = str(ours / "src")          # the runs are child processes
weights, workers, runs_of = vote_weights(ours / "splits" / "source_pixel_counts.json"), max(1, os.cpu_count() // 2), {}
for seed in SEEDS:
    cfg = p3_config(seed, paths, weights, workers)
    rc = RunConfig.from_dict(cfg)
    path = WORK / "configs" / f"{rc.run_id}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg))
    cmd = (sys.executable, "-m", "bright_al.run", "--config", str(path), "--repo", str(ours))   # no --cleanup: arms share a folder
    runs_of[seed] = (rc, runs / rc.run_id, rc.budgets(n_pool), cmd)
print("budgets:", runs_of[SEEDS[0]][2])
logs, status = WORK / "logs" / f"session{session['n']}", {}

def left() -> float:
    return SESSION_H * 3600 - (time.time() - SESSION_T0)

def round0_done(seed: int) -> bool:
    return (runs_of[seed][1] / "shared" / "result_r0.json").exists()

def remaining(seed: int) -> dict:
    rc, run_dir, budgets, _ = runs_of[seed]
    return {arm: arm_cost(run_dir, arm, budgets, rc.epochs, rc.batch) for arm in rc.arms}

# rounds 0 side by side, each once before any of its arms reads it; then every arm of every seed on both GPUs
status |= run_jobs([Job(f"s{s}_round0", runs_of[s][3] + ("--round0-only",), 1) for s in SEEDS if not round0_done(s)],
                   [0, 1], left(), logs)
jobs = [Job(f"s{s}_{arm}", runs_of[s][3] + ("--arms", arm), cost) for s in SEEDS if round0_done(s)
        for arm, cost in remaining(s).items() if cost]
status |= run_jobs(jobs, [0, 1], left(), logs)
session.update(status=status, wall_h=round((time.time() - SESSION_T0) / 3600, 2))
log_file.write_text(json.dumps(log, indent=2))
print(json.dumps(status, indent=2), f"| session wall {session['wall_h']} h")

frame = rebuild_experiments(runs)                     # the runs have ended: complete and race-free
print(frame[["seed", "arm", "round", "n_labelled", "recall_destroyed", "precision_destroyed", "f1_destroyed", "macro_f1",
             "destroyed_in_labelled", "query_destroyed", "train_seconds", "select_seconds"]].to_string(index=False))
signals = cold_start(frame)
print(signals.to_string(index=False), "| T2 over these seeds:", signals.attrs["t2"])
print("model files:", {p.relative_to(runs).as_posix(): f"{p.stat().st_size / 1e9:.2f} GB" for p in sorted(runs.rglob("*.pt"))})
left_per_seed = {s: remaining(s) for s in SEEDS}
done = all(round0_done(s) and not any(left_per_seed[s].values()) for s in SEEDS)
print("training samples left per seed and arm:", left_per_seed)
print("NEXT SESSION NEEDED:", "no" if done else f"yes, session {SESSION + 1}")""".replace("__SESSION_LOG__", SESSION_LOG)


P3_MATCHED_REFS = "`notebookceb753f85d` (tohum 0) **ve** `notebookdb387d83d7` (tohum 1–2)"   # P3 core outputs


def p3_matched(n: int) -> list[str]:
    """Session n of the class-composition control (protocol section 7): matched random arms of seeds 0-2, which read
    the selections and the shared round 0 of the finished P3 core runs."""
    inputs = (f"`bright-v24-turkey-noto`, `bright-v24-sources` **ve** Your Work → Notebooks → P3 ana deney çıktıları: {P3_MATCHED_REFS}"
              if n == 1 else f"aynı girdiler **ve** Your Work → Notebooks → **{n - 1}. oturumun notebook'u**")
    return [
        f"""# P3 · Sınıf bileşimi kontrolü, {n}. oturum: eşlenmiş rastgele kollar (Türkiye)

Protokol Bölüm 7. Her tohumda (0, 1, 2) iki kol: `matched_entropy` ve `matched_kcenter`. Her turda, entropi ya da k-center kolunun o turda seçtiği hasarsız, hasarlı ve yıkılmış bina sayıları kadar bina, aynı sınıflar içinden rastgele seçilir. Ortak tur 0 (küme ve model) ana deneyin çıktısından kopyalanır, yeniden eğitilmez. Bütçeler ve eğitim ana deneyle aynı: E = 2, ρ = 0,5, öğrenme oranı 1e-5, arka plan kayba dahil, kayıpta sınıf ağırlığı yok, bina tahmini ağırlıklı oyla.

**Süre:** Tahminen 7,5 saat: 6 kol (ana deneyde rastgele kolun süresi kol başına ~2,4 saat) iki GPU'ya dengeli dağılır. 11 saatte kendiliğinden durur, çıktı kaybolmaz.

**Kaggle'da nasıl çalıştırılır:**
- Accelerator **GPU T4 x2**, **Internet açık**.
- **Add Input** → {inputs}.
- **Add-ons → Secrets** → `GITHUB_TOKEN` bu notebook'a bağlı olsun.
- **Save Version → Save & Run All (Commit)**.
- Yanlış ya da eksik girdi eklenirse notebook eğitime başlamadan durur.

**Ne yapar:**
- {"Ana deneyin her tohumdaki çıktısını bulur, ortak tur 0'ı kopyalar ve kolları başlatır." if n == 1 else f"{n - 1}. oturumun çıktısını kopyalar, 1. oturumdaki kod sürümünü çeker ve kaldığı yerden devam eder."}
- Sonunda her kolun her turda sınıf sayılarının ana deneydeki eşiyle birebir aynı olduğunu kontrol eder (`CLASS COUNTS MATCH`).
- Çıktı `/kaggle/working/p3_matched/` altında: `runs/experiments.csv`, her tohum, kol ve tur için seçilen binalar, test tahminleri ve sonuçlar, oturum günlüğü `p3_matched_session.json`, koşu günlükleri `logs/`. Günlüğün sonunda `NEXT SESSION NEEDED`.""",
        BOOTSTRAP.replace("__WORK__", "/kaggle/working/p3_matched").replace(
            'OUR_REF = "main"  # the resolved commit is logged below',
            SESSION_PIN.replace("__SESSION_FILE__", "p3_matched_session.json").replace("__SESSION__", str(n))),
        P3_MATCHED_RUN,
    ]


P3_MATCHED_RUN = """import datetime
import numpy as np
import torch, yaml
from bright_al import pilot
from bright_al.config import RunConfig
from bright_al.dataset import find_dataset
from bright_al.noto import vote_weights
from bright_al.p3 import MATCHED_EXPERIMENT, arm_cost, copy_round0, p3_config
from bright_al.run import load_index
from bright_al.runlog import rebuild_experiments
from bright_al.selection import MATCHED, class_counts, reference_arm
from bright_al.session import Job, run_jobs
from bright_al.sources import EXPECTED_TILES as SOURCE_EXPECTED
from bright_al.splits import POOL, SplitManifest
from bright_al.tiles import TileStore

SEEDS, SESSION_H = (0, 1, 2), 11.0   # Kaggle stops a session at 12 h; runs stop in time and resume in the next session
assert torch.cuda.device_count() == 2, "select the GPU T4 x2 accelerator"
REFS = {s: sorted(Path("/kaggle/input").rglob(f"runs/p3_core_s{s}/shared/result_r0.json")) for s in SEEDS}
assert all(len(v) == 1 for v in REFS.values()), f"attach the P3 core outputs of seeds 0, 1 and 2 once each; found {REFS}"
REFS = {s: v[0].parents[1] for s, v in REFS.items()}
__SESSION_LOG__

data, sources, ours, runs = pilot.find_data_root(), find_dataset(dict(SOURCE_EXPECTED)), CODE / "ours", WORK / "runs"
manifest = SplitManifest.load(ours / "splits" / "split_manifest.csv")
paths = {"data": str(data), "bright_root": str(BRIGHT_ROOT), "manifest": str(ours / "splits" / "split_manifest.csv"),
         "init_checkpoint": str(data / "checkpoints" / "ckpt_DamageFormer_cross_event_zeroshot_turkey-earthquake.pth"),
         "out": str(runs), "source_tiles": str(ours / "splits" / "source_tiles.txt"), "source_data": str(sources)}
index = load_index(manifest, TileStore(data), runs)   # builds the index cache once, before the runs
n_pool = len(index.ids(POOL))
assert n_pool == 84_668, n_pool

os.environ["PYTHONPATH"] = str(ours / "src")          # the runs are child processes
weights, workers, runs_of = vote_weights(ours / "splits" / "source_pixel_counts.json"), max(1, os.cpu_count() // 2), {}
for seed in SEEDS:
    cfg = p3_config(seed, {**paths, "reference_run": str(REFS[seed])}, weights, workers, arms=MATCHED,
                    experiment=MATCHED_EXPERIMENT)
    rc = RunConfig.from_dict(cfg)
    path = WORK / "configs" / f"{rc.run_id}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg))
    cmd = (sys.executable, "-m", "bright_al.run", "--config", str(path), "--repo", str(ours))   # no --cleanup: arms share a folder
    runs_of[seed] = (rc, runs / rc.run_id, rc.budgets(n_pool), cmd)
    print(f"seed {seed}: reference {REFS[seed]}; round 0 copied from it: {copy_round0(REFS[seed], runs / rc.run_id)}")
print("budgets:", runs_of[SEEDS[0]][2])
logs, status = WORK / "logs" / f"session{session['n']}", {}

def left() -> float:
    return SESSION_H * 3600 - (time.time() - SESSION_T0)

def round0_done(seed: int) -> bool:
    return (runs_of[seed][1] / "shared" / "result_r0.json").exists()

def remaining(seed: int) -> dict:
    rc, run_dir, budgets, _ = runs_of[seed]
    return {arm: arm_cost(run_dir, arm, budgets, rc.epochs, rc.batch) for arm in rc.arms}

# round 0 is retrained only where the core run's model state was missing (protocol section 7)
status |= run_jobs([Job(f"s{s}_round0", runs_of[s][3] + ("--round0-only",), 1) for s in SEEDS if not round0_done(s)],
                   [0, 1], left(), logs)
jobs = [Job(f"s{s}_{arm}", runs_of[s][3] + ("--arms", arm), cost) for s in SEEDS if round0_done(s)
        for arm, cost in remaining(s).items() if cost]
status |= run_jobs(jobs, [0, 1], left(), logs)
session.update(status=status, wall_h=round((time.time() - SESSION_T0) / 3600, 2))
log_file.write_text(json.dumps(log, indent=2))
print(json.dumps(status, indent=2), f"| session wall {session['wall_h']} h")

frame = rebuild_experiments(runs)                     # the runs have ended: complete and race-free
print(frame[frame.experiment == MATCHED_EXPERIMENT][["seed", "arm", "round", "n_labelled", "destroyed_in_labelled",
      "query_destroyed", "train_seconds", "eval_seconds"]].to_string(index=False))
labels, match = index.frame["label"].to_numpy(), True
for s in SEEDS:                                       # class counts of every finished round against the strategy's
    for arm in MATCHED:
        for r in range(1, len(runs_of[s][2])):
            mine = runs_of[s][1] / arm / f"labelled_r{r}.npy"
            if mine.exists():
                theirs = REFS[s] / reference_arm(arm) / f"labelled_r{r}.npy"
                match &= bool(np.array_equal(class_counts(labels, np.load(mine)), class_counts(labels, np.load(theirs))))
print("CLASS COUNTS MATCH:", match)
print("model files:", {p.relative_to(runs).as_posix(): f"{p.stat().st_size / 1e9:.2f} GB" for p in sorted(runs.rglob("*.pt"))})
left_per_seed = {s: remaining(s) for s in SEEDS}
done = all(round0_done(s) and not any(left_per_seed[s].values()) for s in SEEDS)
print("training samples left per seed and arm:", left_per_seed)
print("NEXT SESSION NEEDED:", "no" if done else f"yes, session {SESSION + 1}")""".replace("__SESSION_LOG__", SESSION_LOG)



def derive(text: str, *pairs: tuple[str, str]) -> str:
    """text with each old part replaced once; an old part that does not occur exactly once is an error."""
    for old, new in pairs:
        if text.count(old) != 1:
            raise ValueError(f"expected one occurrence of {old[:60]!r}")
        text = text.replace(old, new)
    return text


def p3_stratified(n: int) -> list[str]:
    """Session n of the stratified arm (protocol section 7): random within the strata of the model's building
    prediction, seeds 0-2, from the shared round 0 of the finished P3 core runs."""
    inputs = (f"`bright-v24-turkey-noto`, `bright-v24-sources` **ve** Your Work → Notebooks → P3 ana deney çıktıları: {P3_MATCHED_REFS}"
              if n == 1 else f"aynı girdiler **ve** Your Work → Notebooks → **{n - 1}. oturumun notebook'u**")
    return [
        f"""# P3 · Tahmine göre tabakalı rastgele kol, {n}. oturum (Türkiye)

Protokol Bölüm 7. Her tohumda (0, 1, 2) bir kol: `stratified`. Her turda model havuzdaki etiketsiz binalara testteki kuralla (ağırlıklı oy) tahmin verir; sorgunun yarısı "hasarlı" ya da "yıkılmış" denen binalardan (azsa hepsi), kalanı "hasarsız" denenlerden rastgele seçilir. Gerçek etiket kullanılmaz. Ortak tur 0 (küme ve model) ana deneyin çıktısından kopyalanır, yeniden eğitilmez. Bütçeler ve eğitim ana deneyle aynı: E = 2, ρ = 0,5, öğrenme oranı 1e-5, arka plan kayba dahil, kayıpta sınıf ağırlığı yok, bina tahmini ağırlıklı oyla.

**Süre:** Tahminen 5–5,5 saat: 3 kol (ana deneyde entropi kolu kol başına ~2,6 saat) iki GPU'ya dağılır. 11 saatte kendiliğinden durur, çıktı kaybolmaz.

**Kaggle'da nasıl çalıştırılır:**
- Accelerator **GPU T4 x2**, **Internet açık**.
- **Add Input** → {inputs}.
- **Add-ons → Secrets** → `GITHUB_TOKEN` bu notebook'a bağlı olsun.
- **Save Version → Save & Run All (Commit)**.
- Yanlış ya da eksik girdi eklenirse notebook eğitime başlamadan durur.

**Ne yapar:**
- {"Ana deneyin her tohumdaki çıktısını bulur, ortak tur 0'ı kopyalar ve kolları başlatır." if n == 1 else f"{n - 1}. oturumun çıktısını kopyalar, 1. oturumdaki kod sürümünü çeker ve kaldığı yerden devam eder."}
- Sonunda her tohum ve tur için hasar tabakasının büyüklüğünü, oradan seçilen bina sayısını ve bunların gerçek sınıflarını yazar.
- Çıktı `/kaggle/working/p3_stratified/` altında: `runs/experiments.csv`, her tohum ve tur için seçilen binalar, tabaka kayıtları (`strata_r*.json`), test tahminleri ve sonuçlar, oturum günlüğü `p3_stratified_session.json`, koşu günlükleri `logs/`. Günlüğün sonunda `NEXT SESSION NEEDED`.""",
        BOOTSTRAP.replace("__WORK__", "/kaggle/working/p3_stratified").replace(
            'OUR_REF = "main"  # the resolved commit is logged below',
            SESSION_PIN.replace("__SESSION_FILE__", "p3_stratified_session.json").replace("__SESSION__", str(n))),
        P3_STRATIFIED_RUN,
    ]


# the matched notebook's code with the stratified arm; p3_matched_1.ipynb itself is unchanged
P3_STRATIFIED_RUN = derive(
    P3_MATCHED_RUN,
    ("from bright_al.p3 import MATCHED_EXPERIMENT, arm_cost, copy_round0, p3_config",
     "from bright_al.p3 import STRATIFIED_EXPERIMENT, arm_cost, copy_round0, p3_config"),
    ("from bright_al.selection import MATCHED, class_counts, reference_arm", "from bright_al.selection import STRATIFIED"),
    ("arms=MATCHED,\n                    experiment=MATCHED_EXPERIMENT)",
     "arms=(STRATIFIED,),\n                    experiment=STRATIFIED_EXPERIMENT)"),
    ("frame[frame.experiment == MATCHED_EXPERIMENT]", "frame[frame.experiment == STRATIFIED_EXPERIMENT]"),
    ("""labels, match = index.frame["label"].to_numpy(), True
for s in SEEDS:                                       # class counts of every finished round against the strategy's
    for arm in MATCHED:
        for r in range(1, len(runs_of[s][2])):
            mine = runs_of[s][1] / arm / f"labelled_r{r}.npy"
            if mine.exists():
                theirs = REFS[s] / reference_arm(arm) / f"labelled_r{r}.npy"
                match &= bool(np.array_equal(class_counts(labels, np.load(mine)), class_counts(labels, np.load(theirs))))
print("CLASS COUNTS MATCH:", match)
""", """labels = index.frame["label"].to_numpy()
for s in SEEDS:                                       # the damage stratum per round and the true classes drawn there
    prev, d = np.load(runs_of[s][1] / "shared" / "labelled_r0.npy"), runs_of[s][1] / STRATIFIED
    for r in range(1, len(runs_of[s][2])):
        if not (d / f"labelled_r{r}.npy").exists():
            break
        lab, st = np.load(d / f"labelled_r{r}.npy"), json.loads((d / f"strata_r{r}.json").read_text())
        picks = labels[lab[len(prev):][:st["query_from_damage"]]]
        print(f"seed {s} round {r}: predicted damage {st['predicted_damage']} of {st['unlabelled']}; "
              f"{st['query_from_damage']} of {st['query_size']} drawn there, intact / damaged / destroyed "
              f"{[int((picks == c).sum()) for c in (1, 2, 3)]}")
        prev = lab
"""))

P4_RQ3_K4 = [
    """# P4 · RQ3 K4: üst sınır modeli, testte optik sıfır

Eğitim yok, yalnız tahmin (protokol Bölüm 8, 28 Aralık notu). P1 üst sınırının 3 tohumdaki son modeli (K1) test karolarında iki kez çalıştırılır:
- **K1 yeniden:** optik açık. Kayıtlı 3. epoch sonucuyla karşılaştırılır; tahmini değişen bina tohum başına en fazla %0,1 olmalı (doğru model ve kod sağlaması).
- **K4:** olay öncesi optik normalize uzayda sıfır, SAR aynı.

**Kaggle'da nasıl çalıştırılır:**
- Accelerator **GPU T4 x2**, **Internet açık**.
- **Add Input** → Your Datasets → `bright-v24-turkey-noto` **ve** Your Work → Notebooks → **üst sınırın 3. oturumu** (`notebook3cfcdd3f12`, yalnız o).
- **Add-ons → Secrets** → `GITHUB_TOKEN` bu notebook'a bağlı olsun.
- **Save Version → Save & Run All (Commit)**. Tahmini süre 30 dakika (6 test geçişi × 220 karo).
- Yanlış ya da eksik girdi eklenirse notebook ilk hücrelerde durur, kota harcamaz.

**Çıktı** `/kaggle/working/p4_rq3_k4/` altında: `rq3_k4.json` (özet), her tohum ve koşul için `K1_s<t>.json`, `K4_s<t>.json` ve bina başına tahminler `*_test_buildings.csv`.""",
    BOOTSTRAP.replace("__WORK__", "/kaggle/working/p4_rq3_k4"),
    """import torch
from bright_al import pilot
from bright_al.models import build, load_checkpoint
from bright_al.predictions import KEY, read_checked, vote_aggregator
from bright_al.rq3 import CONDITIONS, MAX_CHANGED, changed_share, measure_condition
from bright_al.splits import SplitManifest
from bright_al.tiles import TileStore
from bright_al.upper_bound import EPOCHS, FINAL_WEIGHTS, FULL, SEEDS

assert torch.cuda.is_available(), "select the GPU T4 x2 accelerator"
found = sorted(Path("/kaggle/input").rglob("upper_bound_session.json"))
assert len(found) == 1, f"attach exactly one upper-bound output, session 3's; found {found}"
ub = found[0].parent
runs = {s: ub / "runs" / f"p1_upper_bound_s{s}" for s in SEEDS}
missing = [str(p) for d in runs.values() for p in (d / FINAL_WEIGHTS, d / FULL / f"result_r{EPOCHS}.json") if not p.exists()]
assert not missing, f"not the finished upper bound (session 3): missing {missing}"
data = pilot.find_data_root()
store, manifest = TileStore(data), SplitManifest.load(CODE / "ours" / "splits" / "split_manifest.csv")   # hash-checked
agg = vote_aggregator(sorted((ub / "configs").glob("*.yaml")))
device, workers = torch.device("cuda"), max(1, os.cpu_count() - 1)
report = {"our_commit": our_commit, "upper_bound_commit": json.loads(found[0].read_text())["our_commit"], "seeds": {}}
print("upper bound:", ub, "| trained at", report["upper_bound_commit"])""",
    """for seed in SEEDS:
    model = build("damageformer", BRIGHT_ROOT)
    load_checkpoint(model, runs[seed] / FINAL_WEIGHTS)
    row = {}
    for cond, zero_pre in CONDITIONS.items():
        t0 = time.time()
        m = measure_condition(model, store, manifest, device, agg, zero_pre, WORK / f"{cond}_s{seed}_test_buildings.csv", workers)
        (WORK / f"{cond}_s{seed}.json").write_text(json.dumps(m, indent=2))
        row[cond] = {k: m[k] for k in ("recall_destroyed", "precision_destroyed", "f1_destroyed", "recall_damaged", "macro_f1")}
        row[cond]["seconds"] = round(time.time() - t0)
    saved = read_checked(runs[seed] / FULL / f"test_buildings_r{EPOCHS}.csv", runs[seed] / FULL / f"result_r{EPOCHS}.json", agg)
    rerun = read_checked(WORK / f"K1_s{seed}_test_buildings.csv", WORK / f"K1_s{seed}.json", agg)
    rerun = saved[KEY].merge(rerun, on=KEY, how="left")
    assert not rerun.pred.isna().any(), "the K1 re-run misses saved test buildings"
    row["K1_changed_share"] = changed_share(saved.pred.to_numpy(), rerun.pred.to_numpy())
    row["K1_check_passed"] = row["K1_changed_share"] <= MAX_CHANGED
    report["seeds"][seed] = row
    (WORK / "rq3_k4.json").write_text(json.dumps(report, indent=2))
    print(f"seed {seed}: K1 re-run changed {100 * row['K1_changed_share']:.3f} % of the buildings "
          f"({'check passed' if row['K1_check_passed'] else 'CHECK FAILED'})")
    for cond in CONDITIONS:
        print(f"    {cond}: " + "  ".join(f"{k} {v:.3f}" if k != "seconds" else f"{v} s" for k, v in row[cond].items()))
    del model
    torch.cuda.empty_cache()
print("ALL K1 CHECKS PASSED:", all(r["K1_check_passed"] for r in report["seeds"].values()))""",
]

NOTEBOOKS = {"f2_data_prep": DATA_PREP, "f2_pilot": PILOT, "f2_resume_check": RESUME, "p0_smoke": P0_SMOKE,
             "p0_sources_prep": P0_SOURCES_PREP,
             "p1_noto_aggregation": P1_NOTO_AGGREGATION,
             "p1_noto_background": P1_NOTO_BACKGROUND,
             "p1_noto_frozen": P1_NOTO_FROZEN,
             "p1_noto_loss": P1_NOTO_LOSS,
             "p1_noto_lr": P1_NOTO_LR,
             **{f"p1_upper_bound_{n}": p1_upper_bound(n) for n in range(1, UPPER_BOUND_SESSIONS + 1)},
             **{f"p1_noto_grid_s{s}": p1_noto_grid(s) for s in (0, 1, 2)},
             **{f"p3_core_s12_{n}": p3_core((1, 2), n) for n in range(1, P3_SESSIONS + 1)},   # p3_core_s0_1: kept as run
             **{f"p3_core_s34_{n}": p3_core((3, 4), n, P3_CORE_COMMIT) for n in range(1, P3_SESSIONS + 1)},
             "p3_matched_1": p3_matched(1), "p3_stratified_1": p3_stratified(1),
             "p4_rq3_k4": P4_RQ3_K4}

if __name__ == "__main__":
    for name in sys.argv[1:] or NOTEBOOKS:
        write(name, NOTEBOOKS[name])
