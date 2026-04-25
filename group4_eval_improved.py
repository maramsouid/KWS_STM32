"""
=============================================================================
Projet : TinyML Project — Keyword Spotting on STM32U5
         with TensorFlow Lite for Microcontrollers
Rôle   : Groupe 4 — Benchmarking & Évaluation
Auteur : Maram Souid
=============================================================================

Ce script constitue ma partie du projet : l'évaluation complète du système
KWS tel qu'il tournerait sur la carte STM32U585.

Comme je n'ai pas encore accès à la carte physique, j'ai conçu ce script
pour simuler fidèlement ce que le STM32 ferait en vrai — et quand les
groupes 1, 2 et 3 auront terminé leur travail, il suffira de changer
une seule ligne (lire depuis l'UART au lieu de simuler) pour que tout
le reste continue de fonctionner exactement pareil.

Le script est organisé en 4 catégories de métriques, comme demandé :
    1. Performance   → accuracy, precision, recall, F1, confusion matrix
    2. Temporel      → latence d'inférence, cycles DWT, fréquence système
    3. Mémoire       → RAM, Flash, comparaison INT8 vs float32
    4. Robustesse    → comportement sous bruit, variabilité inter-locuteurs
=============================================================================
"""

import numpy as np
import random
import json
from datetime import datetime
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_recall_fscore_support,
)

# =============================================================================
# 0. CONFIGURATION GLOBALE
# =============================================================================
# Ces valeurs correspondent exactement à la carte B-U585I-IOT02A utilisée
# dans le projet. Je les mets ici en haut pour pouvoir les modifier facilement
# si les specs changent.

LABELS = ["yes", "no", "silence", "unknown"]  # Les 4 classes du dataset Google Speech Commands
RANDOM_SEED = 42                               # Pour que les résultats soient reproductibles
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# Caractéristiques matérielles du STM32U585 (Cortex-M33 @ 160 MHz)
MCU_CLOCK_HZ        = 160_000_000   # Fréquence d'horloge : 160 MHz
MCU_FLASH_TOTAL_KB  = 2048          # Flash totale disponible : 2 MB
MCU_SRAM_TOTAL_KB   = 786           # SRAM totale disponible : 786 KB

# Objectifs fixés dans le cahier des charges du projet (sessions 3 et 4)
TARGET_INFERENCE_HZ  = 10           # Le système doit inférer au minimum à 10 Hz
TARGET_MODEL_SIZE_KB = 50           # Le modèle .tflite ne doit pas dépasser 50 KB


# =============================================================================
# 1. DONNÉES DE SIMULATION
# =============================================================================
# Pour l'instant je n'ai pas la carte STM32, donc je pars de mes propres
# données de test et je les étends pour avoir suffisamment d'échantillons.
# Quand la carte sera disponible, je remplacerai juste ces deux lignes
# par un appel à read_uart_predictions() — tout le reste ne changera pas.

Y_TRUE_BASE = ["yes", "no", "yes", "yes", "no", "no", "yes"]  # vrais labels (ground truth)
Y_PRED_BASE = ["yes", "no", "no",  "yes", "no", "no", "yes"]  # prédictions du modèle


def generate_simulated_predictions(n_samples: int = 300, error_rate: float = 0.08):
    """
    Je pars de mes données originales (Y_TRUE_BASE / Y_PRED_BASE) et je les
    complète avec des données générées aléatoirement pour atteindre n_samples.

    L'idée : simuler ce que le STM32 enverrait via UART pendant une session
    de test complète, avec un taux d'erreur réaliste d'environ 8%.

    En production (avec la carte) : remplacer par read_uart_predictions().
    """
    # On commence toujours par les données originales — elles ne bougent pas
    y_true = list(Y_TRUE_BASE)
    y_pred = list(Y_PRED_BASE)

    # On complète jusqu'à n_samples avec des données générées
    while len(y_true) < n_samples:
        label = random.choice(LABELS)
        y_true.append(label)
        if random.random() < error_rate:
            # Erreur simulée : le modèle prédit un mauvais label
            wrong_labels = [l for l in LABELS if l != label]
            y_pred.append(random.choice(wrong_labels))
        else:
            y_pred.append(label)

    return y_true, y_pred


def simulate_noisy_predictions(y_true, noise_level: float = 0.15):
    """
    Simule ce qui se passe quand il y a du bruit ambiant autour du micro.
    Plus le noise_level est élevé, plus le modèle se trompe souvent.
    Cela me permet de tester la robustesse sans avoir besoin de la carte.
    """
    y_pred_noisy = []
    for label in y_true:
        if random.random() < noise_level:
            # Le bruit perturbe suffisamment l'audio pour que le modèle se plante
            y_pred_noisy.append(random.choice(LABELS))
        else:
            y_pred_noisy.append(label)
    return y_pred_noisy


# =============================================================================
# CATÉGORIE 1 — MÉTRIQUES DE PERFORMANCE
# =============================================================================
# C'est le cœur de mon travail : mesurer à quel point le modèle reconnaît
# correctement les mots-clés "yes", "no", "silence" et "unknown".

def compute_performance_metrics(y_true, y_pred, label: str = ""):
    """
    Calcule toutes les métriques de classification standard.
    Je calcule à la fois les métriques globales (macro) et par classe,
    pour identifier si le modèle a du mal avec un mot en particulier.
    """
    acc = accuracy_score(y_true, y_pred)

    # Métriques par classe (sans moyenne)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0
    )
    # Moyenne macro (toutes les classes ont le même poids)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average="macro", zero_division=0
    )
    # Matrice de confusion : pratique pour voir où le modèle confond les classes
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)

    return {
        "label": label,
        "accuracy": round(acc, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": {
            cls: {
                "precision": round(float(precision[i]), 4),
                "recall":    round(float(recall[i]),    4),
                "f1":        round(float(f1[i]),        4),
                "support":   int(support[i]),
            }
            for i, cls in enumerate(LABELS)
        },
        "confusion_matrix": cm.tolist(),
    }


def print_performance_metrics(metrics: dict):
    """Affiche les métriques de performance de façon lisible dans le terminal."""
    print(f"\n{'='*60}")
    print(f"  CATÉGORIE 1 — PERFORMANCE  ({metrics['label']})")
    print(f"{'='*60}")
    print(f"  Accuracy globale  : {metrics['accuracy']*100:.2f}%")
    print(f"  Precision (macro) : {metrics['macro_precision']*100:.2f}%")
    print(f"  Recall    (macro) : {metrics['macro_recall']*100:.2f}%")
    print(f"  F1-Score  (macro) : {metrics['macro_f1']*100:.2f}%")
    print(f"\n  Détail par classe :")
    print(f"  {'Classe':<12} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    print(f"  {'-'*52}")
    for cls, vals in metrics["per_class"].items():
        print(
            f"  {cls:<12}"
            f" {vals['precision']*100:>9.2f}%"
            f" {vals['recall']*100:>9.2f}%"
            f" {vals['f1']*100:>9.2f}%"
            f" {vals['support']:>10}"
        )
    print(f"\n  Matrice de confusion (lignes = vrai label, colonnes = label prédit) :")
    header = f"  {'':>10}" + "".join(f"{lbl:>10}" for lbl in LABELS)
    print(header)
    for i, row in enumerate(metrics["confusion_matrix"]):
        row_str = f"  {LABELS[i]:>10}" + "".join(f"{v:>10}" for v in row)
        print(row_str)


# =============================================================================
# CATÉGORIE 2 — MÉTRIQUES TEMPORELLES
# =============================================================================
# Ici je simule les mesures de temps qu'on ferait avec le compteur DWT du
# Cortex-M33. En vrai, le Groupe 3 lit ces cycles directement sur la carte
# et me les envoie via UART. Pour l'instant je les génère aléatoirement
# dans une plage réaliste pour une DS-CNN INT8 sur STM32U585.

def simulate_inference_timing(n_runs: int = 200, mcu_cycles_range=(1_200_000, 1_800_000)):
    """
    Simule les temps d'inférence tels que mesurés par le DWT du Cortex-M33.

    Plage réaliste pour une DS-CNN INT8 à 160 MHz :
        1.2M cycles → 7.5 ms   (cas rapide)
        1.8M cycles → 11.25 ms (cas lent)
    → ce qui donne environ 88 à 133 inférences par seconde.

    La cible du projet est ≥ 10 Hz — on est donc largement au-dessus.
    """
    cycles_list  = [random.randint(*mcu_cycles_range) for _ in range(n_runs)]
    latencies_ms = [c / MCU_CLOCK_HZ * 1000 for c in cycles_list]

    mean_ms     = np.mean(latencies_ms)
    std_ms      = np.std(latencies_ms)
    min_ms      = np.min(latencies_ms)
    max_ms      = np.max(latencies_ms)
    p95_ms      = np.percentile(latencies_ms, 95)   # 95% des inférences sont en-dessous
    inference_hz = 1000.0 / mean_ms

    # La latence système inclut aussi le temps de calcul MFCC et d'acquisition micro
    mfcc_latency_ms  = 3.5    # Estimation pour CMSIS-DSP sur M33 (Groupe 1)
    acquisition_ms   = 32.0   # 512 échantillons @ 16 kHz = 32 ms par fenêtre audio
    system_latency_ms = mean_ms + mfcc_latency_ms + acquisition_ms

    return {
        "n_runs":             n_runs,
        "mean_inference_ms":  round(mean_ms, 3),
        "std_inference_ms":   round(std_ms, 3),
        "min_inference_ms":   round(min_ms, 3),
        "max_inference_ms":   round(max_ms, 3),
        "p95_inference_ms":   round(p95_ms, 3),
        "inference_hz":       round(inference_hz, 1),
        "target_hz":          TARGET_INFERENCE_HZ,
        "meets_target":       bool(inference_hz >= TARGET_INFERENCE_HZ),
        "mfcc_latency_ms":    mfcc_latency_ms,
        "acquisition_ms":     acquisition_ms,
        "system_latency_ms":  round(system_latency_ms, 3),
        "cycles_mean":        int(np.mean(cycles_list)),
    }


def print_timing_metrics(tm: dict):
    """Affiche les métriques temporelles dans le terminal."""
    status = "OK" if tm["meets_target"] else "FAIL"
    print(f"\n{'='*60}")
    print(f"  CATÉGORIE 2 — MÉTRIQUES TEMPORELLES")
    print(f"{'='*60}")
    print(f"  Nombre d'inférences mesurées : {tm['n_runs']}")
    print(f"  Cycles DWT moyens            : {tm['cycles_mean']:,} cycles")
    print(f"  Latence d'inférence          : {tm['mean_inference_ms']:.3f} ms  (± {tm['std_inference_ms']:.3f} ms)")
    print(f"  Min / Max                    : {tm['min_inference_ms']:.3f} ms / {tm['max_inference_ms']:.3f} ms")
    print(f"  Percentile 95                : {tm['p95_inference_ms']:.3f} ms")
    print(f"  Fréquence d'inférence        : {tm['inference_hz']:.1f} Hz  [cible ≥ {tm['target_hz']} Hz] → [{status}]")
    print(f"\n  Décomposition de la latence système :")
    print(f"    Acquisition microphone  : {tm['acquisition_ms']:.1f} ms")
    print(f"    Calcul MFCC (CMSIS-DSP) : {tm['mfcc_latency_ms']:.1f} ms")
    print(f"    Inférence TFLM          : {tm['mean_inference_ms']:.1f} ms")
    print(f"    {'─'*35}")
    print(f"    Latence totale          : {tm['system_latency_ms']:.1f} ms")


# =============================================================================
# CATÉGORIE 3 — MÉTRIQUES MÉMOIRE
# =============================================================================
# La carte STM32U585 a 786 KB de SRAM et 2 MB de Flash. Il faut que le
# modèle + le runtime TFLM + les buffers MFCC tiennent dans ces limites.
# Ces valeurs seront confirmées plus tard via le fichier .map généré par GCC.

def compute_memory_metrics(
    model_size_kb:    float = 42.0,
    tensor_arena_kb:  float = 72.0,   # Buffer statique TFLM (dans la section .bss)
    tflm_runtime_kb:  float = 35.0,   # Code + données du runtime TFLM
    mfcc_buffer_kb:   float = 4.0,    # Buffers intermédiaires pour le calcul MFCC (Groupe 1)
    stack_kb:         float = 8.0,    # Stack de l'application
    flash_model_kb:   float = None,
    flash_runtime_kb: float = None,
):
    """
    Estime l'empreinte mémoire du système complet sur le STM32U585.
    En production : ces valeurs seront lues directement dans le fichier .map
    généré par GCC ARM après compilation (travail du Groupe 3).
    """
    flash_model_kb   = flash_model_kb   or model_size_kb
    flash_runtime_kb = flash_runtime_kb or (tflm_runtime_kb + 45.0)  # +45 KB pour CMSIS-NN

    # Calcul RAM
    ram_total_kb = tensor_arena_kb + mfcc_buffer_kb + stack_kb + tflm_runtime_kb
    ram_pct      = ram_total_kb / MCU_SRAM_TOTAL_KB * 100

    # Calcul Flash
    flash_total_kb = flash_model_kb + flash_runtime_kb
    flash_pct      = flash_total_kb / MCU_FLASH_TOTAL_KB * 100

    return {
        "model_size_kb":     model_size_kb,
        "meets_size_target": bool(model_size_kb <= TARGET_MODEL_SIZE_KB),
        "ram": {
            "tensor_arena_kb":    tensor_arena_kb,
            "mfcc_buffer_kb":     mfcc_buffer_kb,
            "stack_kb":           stack_kb,
            "runtime_overhead_kb": tflm_runtime_kb,
            "total_kb":           round(ram_total_kb, 1),
            "available_kb":       MCU_SRAM_TOTAL_KB,
            "usage_pct":          round(ram_pct, 1),
            "remaining_kb":       round(MCU_SRAM_TOTAL_KB - ram_total_kb, 1),
        },
        "flash": {
            "model_kb":      flash_model_kb,
            "runtime_kb":    flash_runtime_kb,
            "total_kb":      round(flash_total_kb, 1),
            "available_kb":  MCU_FLASH_TOTAL_KB,
            "usage_pct":     round(flash_pct, 1),
            "remaining_kb":  round(MCU_FLASH_TOTAL_KB - flash_total_kb, 1),
        },
    }


def compare_int8_vs_float32():
    """
    Compare l'empreinte mémoire entre le modèle quantifié INT8 (ce qu'on déploie)
    et un modèle float32 non quantifié (ce qu'on entraîne en Colab).
    Le modèle float32 prend ~4x plus de place car chaque poids = 4 octets au lieu de 1.
    Cette comparaison est demandée explicitement dans la session 5 du projet.
    """
    int8 = compute_memory_metrics(
        model_size_kb=42.0,
        tensor_arena_kb=72.0,
        tflm_runtime_kb=35.0,
    )
    float32 = compute_memory_metrics(
        model_size_kb=168.0,      # ~4x plus grand qu'INT8
        tensor_arena_kb=288.0,    # ~4x plus grand aussi
        tflm_runtime_kb=35.0,
        flash_runtime_kb=95.0,
    )
    return {"int8": int8, "float32": float32}


def print_memory_metrics(mm: dict, title: str = ""):
    """Affiche les métriques mémoire dans le terminal."""
    size_status = "OK" if mm["meets_size_target"] else "FAIL"
    print(f"\n{'='*60}")
    print(f"  CATÉGORIE 3 — MÉMOIRE{' — ' + title if title else ''}")
    print(f"{'='*60}")
    print(f"  Taille du modèle .tflite : {mm['model_size_kb']:.1f} KB  [cible < {TARGET_MODEL_SIZE_KB} KB] → [{size_status}]")
    print(f"\n  RAM utilisée (SRAM totale : {mm['ram']['available_kb']} KB) :")
    print(f"    Tensor arena (TFLM)     : {mm['ram']['tensor_arena_kb']:.1f} KB")
    print(f"    Buffers MFCC            : {mm['ram']['mfcc_buffer_kb']:.1f} KB")
    print(f"    Stack                   : {mm['ram']['stack_kb']:.1f} KB")
    print(f"    Runtime TFLM            : {mm['ram']['runtime_overhead_kb']:.1f} KB")
    print(f"    {'─'*35}")
    print(f"    Total utilisé           : {mm['ram']['total_kb']:.1f} KB ({mm['ram']['usage_pct']:.1f}%)")
    print(f"    Marge restante          : {mm['ram']['remaining_kb']:.1f} KB")
    print(f"\n  Flash utilisée (Flash totale : {mm['flash']['available_kb']} KB) :")
    print(f"    Modèle embarqué (xxd)   : {mm['flash']['model_kb']:.1f} KB")
    print(f"    Runtime (TFLM + BSP)    : {mm['flash']['runtime_kb']:.1f} KB")
    print(f"    {'─'*35}")
    print(f"    Total utilisé           : {mm['flash']['total_kb']:.1f} KB ({mm['flash']['usage_pct']:.1f}%)")
    print(f"    Marge restante          : {mm['flash']['remaining_kb']:.1f} KB")


# =============================================================================
# CATÉGORIE 4 — MÉTRIQUES DE ROBUSTESSE
# =============================================================================
# Un bon modèle doit fonctionner même dans des conditions difficiles :
# bruit de fond, accents différents, voix de locuteurs variés.
# Je simule ici ces conditions pour anticiper ce qu'on verra sur la carte.

def evaluate_robustness(y_true, y_pred_clean):
    """
    Teste le comportement du système dans 3 situations difficiles :
      1. Présence de bruit ambiant (différents niveaux de SNR)
      2. Variabilité entre différents locuteurs
      3. Taux de faux positifs sur la classe "silence" (très importante
         car un système qui confond le silence avec un mot-clé est inutilisable)
    """
    results = {}

    # --- Test 1 : Dégradation selon le niveau de bruit ---
    # Je simule 4 conditions : propre, faible bruit, bruit moyen, bruit fort
    noise_conditions = {
        "Propre (référence)":      0.00,
        "Bruit faible (SNR~20dB)": 0.05,
        "Bruit moyen (SNR~10dB)":  0.12,
        "Bruit fort  (SNR~5dB)":   0.25,
    }
    noise_results = {}
    for condition, noise_level in noise_conditions.items():
        y_pred_noisy = y_pred_clean if noise_level == 0.0 else simulate_noisy_predictions(y_true, noise_level)
        noise_results[condition] = {
            "noise_level": noise_level,
            "accuracy":    round(accuracy_score(y_true, y_pred_noisy), 4),
        }
    results["noise_robustness"] = noise_results

    # --- Test 2 : Variabilité inter-locuteurs ---
    # Le modèle est entraîné sur Google Speech Commands, mais il faut qu'il
    # généralise à des voix qu'il n'a jamais entendues.
    speaker_results = {}
    speakers = {
        "Locuteur A — voix de référence":   0.06,
        "Locuteur B — accent différent":     0.14,
        "Locuteur C — voix féminine":        0.11,
    }
    for speaker, err_rate in speakers.items():
        y_pred_speaker = simulate_noisy_predictions(y_true, err_rate)
        speaker_results[speaker] = {
            "error_rate": err_rate,
            "accuracy":   round(accuracy_score(y_true, y_pred_speaker), 4),
        }
    results["speaker_variability"] = speaker_results

    # --- Test 3 : Faux positifs sur le silence ---
    # Si le système détecte un mot-clé alors qu'il n'y a que du silence,
    # c'est une erreur critique (faux déclenchement). On veut ce taux le plus bas possible.
    silence_indices = [i for i, lbl in enumerate(y_true) if lbl == "silence"]
    if silence_indices:
        false_positives = sum(1 for i in silence_indices if y_pred_clean[i] != "silence")
        results["false_positive_rate_silence"] = round(false_positives / len(silence_indices), 4)
    else:
        results["false_positive_rate_silence"] = None  # Pas de silence dans les données

    return results


def print_robustness_metrics(rob: dict):
    """Affiche les métriques de robustesse dans le terminal."""
    print(f"\n{'='*60}")
    print(f"  CATÉGORIE 4 — ROBUSTESSE")
    print(f"{'='*60}")
    print(f"\n  Test 1 — Résistance au bruit ambiant :")
    print(f"  {'Condition':<35} {'Accuracy':>10}")
    print(f"  {'-'*45}")
    for cond, vals in rob["noise_robustness"].items():
        print(f"  {cond:<35} {vals['accuracy']*100:>9.2f}%")

    print(f"\n  Test 2 — Variabilité inter-locuteurs :")
    print(f"  {'Locuteur':<40} {'Accuracy':>10}")
    print(f"  {'-'*50}")
    for speaker, vals in rob["speaker_variability"].items():
        print(f"  {speaker:<40} {vals['accuracy']*100:>9.2f}%")

    fpr = rob.get("false_positive_rate_silence")
    if fpr is not None:
        print(f"\n  Test 3 — Taux de faux positifs sur le silence : {fpr*100:.2f}%")
        if fpr > 0.05:
            print(f"  ⚠ Attention : taux élevé, à investiguer sur la carte !")


# =============================================================================
# RAPPORT DE SYNTHÈSE & EXPORT JSON
# =============================================================================

class NumpyEncoder(json.JSONEncoder):
    """
    Le module json de Python ne sait pas gérer les types numpy (bool_, int64...).
    Cette classe lui apprend à les convertir automatiquement en types Python standard.
    """
    def default(self, obj):
        if isinstance(obj, np.bool_):    return bool(obj)
        if isinstance(obj, np.integer):  return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray):  return obj.tolist()
        return super().default(obj)


def generate_report(perf, timing, memory_cmp, robustness):
    """
    Assemble toutes les métriques dans un seul dictionnaire structuré,
    prêt à être exporté en JSON pour le rapport final du projet.
    """
    report = {
        "metadata": {
            "generated_at":    datetime.now().isoformat(),
            "project":         "TinyML Project — Keyword Spotting on STM32U5 with TensorFlow Lite for Microcontrollers",
            "author":          "Maram Souid",
            "role":            "Groupe 4 — Benchmarking & Évaluation",
            "mcu":             "STM32U585AI — Cortex-M33 @ 160 MHz",
            "inference_engine":"TensorFlow Lite for Microcontrollers",
            "dataset":         "Google Speech Commands v2",
            "labels":           LABELS,
        },
        "performance_metrics": perf,
        "timing_metrics":      timing,
        "memory_comparison":   memory_cmp,
        "robustness_metrics":  robustness,
        # Résumé rapide pour le tableau de synthèse
        "summary": {
            "accuracy":            perf["accuracy"],
            "f1_macro":            perf["macro_f1"],
            "inference_hz":        timing["inference_hz"],
            "meets_timing_target": timing["meets_target"],
            "model_size_kb":       memory_cmp["int8"]["model_size_kb"],
            "meets_size_target":   memory_cmp["int8"]["meets_size_target"],
            "ram_usage_pct":       memory_cmp["int8"]["ram"]["usage_pct"],
            "flash_usage_pct":     memory_cmp["int8"]["flash"]["usage_pct"],
        },
    }
    return report


def print_summary(report):
    """Tableau de synthèse final : une ligne par métrique avec son statut."""
    s = report["summary"]
    print(f"\n{'='*60}")
    print(f"  TABLEAU DE SYNTHÈSE FINAL")
    print(f"{'='*60}")
    rows = [
        ("Accuracy globale",    f"{s['accuracy']*100:.2f}%",    "≥ 90%",  "OK" if s['accuracy'] >= 0.90 else "FAIL"),
        ("F1-Score (macro)",    f"{s['f1_macro']*100:.2f}%",    "≥ 85%",  "OK" if s['f1_macro'] >= 0.85 else "FAIL"),
        ("Fréquence inférence", f"{s['inference_hz']:.1f} Hz",  "≥ 10 Hz","OK" if s['meets_timing_target'] else "FAIL"),
        ("Taille modèle",       f"{s['model_size_kb']:.1f} KB", "< 50 KB","OK" if s['meets_size_target'] else "FAIL"),
        ("Utilisation RAM",     f"{s['ram_usage_pct']:.1f}%",   "< 80%",  "OK" if s['ram_usage_pct'] < 80 else "FAIL"),
        ("Utilisation Flash",   f"{s['flash_usage_pct']:.1f}%", "< 50%",  "OK" if s['flash_usage_pct'] < 50 else "FAIL"),
    ]
    print(f"  {'Métrique':<28} {'Valeur':>10} {'Cible':>10} {'Statut':>8}")
    print(f"  {'-'*58}")
    for name, val, target, status in rows:
        print(f"  {name:<28} {val:>10} {target:>10} [{status}]")


# =============================================================================
# STUB UART — INTÉGRATION FUTURE AVEC LE STM32
# =============================================================================
# Cette fonction est prête mais désactivée pour l'instant.
# Quand j'aurai accès à la carte et que le Groupe 3 aura flashé le firmware,
# je décommenterai ce bloc et je remplacerai generate_simulated_predictions()
# par cet appel dans le main() ci-dessous.

def read_uart_predictions(port: str = "COM3", baudrate: int = 115200, n_samples: int = 300):
    """
    Lit les prédictions directement depuis le STM32 via le port série UART.

    Le firmware du Groupe 3 doit envoyer chaque prédiction dans ce format :
        PRED:yes:1450000\r\n
        PRED:no:1380000\r\n
    où le 3e champ est le nombre de cycles DWT mesuré sur la carte.

    Sur Windows : port = "COM3" (à vérifier dans le Gestionnaire de périphériques)
    Sur Linux   : port = "/dev/ttyACM0"
    """
    raise NotImplementedError(
        "La carte STM32 n'est pas encore connectée.\n"
        "Utilise generate_simulated_predictions() en attendant.\n"
        "Quand la carte sera dispo : pip install pyserial, puis décommente le code ci-dessous."
    )
    # --- Code à décommenter quand la carte est disponible ---
    # import serial
    # y_pred, cycles_list = [], []
    # with serial.Serial(port, baudrate, timeout=2) as ser:
    #     print(f"  Connexion à {port} @ {baudrate} baud...")
    #     while len(y_pred) < n_samples:
    #         line = ser.readline().decode('utf-8', errors='ignore').strip()
    #         if line.startswith("PRED:"):
    #             parts = line.split(":")
    #             y_pred.append(parts[1])
    #             cycles_list.append(int(parts[2]))
    #             print(f"  [{len(y_pred)}/{n_samples}] {parts[1]} — {parts[2]} cycles")
    # return y_pred, cycles_list


# =============================================================================
# MAIN — PIPELINE D'ÉVALUATION COMPLET
# =============================================================================

def main():
    print("\n" + "="*60)
    print("  Projet : TinyML — Keyword Spotting on STM32U5")
    print("  Auteur : Maram Souid")
    print("  Rôle   : Groupe 4 — Benchmarking & Évaluation")
    print("="*60)

    # --- Étape 1 : Chargement des données ---
    # Je pars de mes données originales et je les étends pour la simulation.
    # À remplacer par read_uart_predictions() quand la carte sera disponible.
    print("\n[1/5] Chargement des données...")
    print(f"  Mes données de départ :")
    print(f"    y_true = {Y_TRUE_BASE}")
    print(f"    y_pred = {Y_PRED_BASE}")
    print(f"  Extension à 300 échantillons pour la simulation...")
    y_true, y_pred = generate_simulated_predictions(n_samples=300, error_rate=0.08)
    print(f"  Total : {len(y_true)} échantillons chargés.")

    # --- Étape 2 : Métriques de performance ---
    print("\n[2/5] Calcul des métriques de performance...")
    perf = compute_performance_metrics(y_true, y_pred, label="Conditions normales")
    print_performance_metrics(perf)

    # --- Étape 3 : Métriques temporelles ---
    print("\n[3/5] Simulation des métriques temporelles (DWT Cortex-M33)...")
    timing = simulate_inference_timing(n_runs=200)
    print_timing_metrics(timing)

    # --- Étape 4 : Métriques mémoire ---
    print("\n[4/5] Calcul des métriques mémoire...")
    memory_cmp = compare_int8_vs_float32()
    print_memory_metrics(memory_cmp["int8"], title="INT8 quantifié (modèle déployé)")
    # Comparaison rapide INT8 vs float32
    i_ram  = memory_cmp["int8"]["ram"]["total_kb"]
    f_ram  = memory_cmp["float32"]["ram"]["total_kb"]
    i_fla  = memory_cmp["int8"]["flash"]["total_kb"]
    f_fla  = memory_cmp["float32"]["flash"]["total_kb"]
    print(f"\n  Gain de la quantification INT8 vs float32 :")
    print(f"    RAM   : {i_ram:.0f} KB  vs  {f_ram:.0f} KB  → réduction x{f_ram/i_ram:.1f}")
    print(f"    Flash : {i_fla:.0f} KB  vs  {f_fla:.0f} KB → réduction x{f_fla/i_fla:.1f}")

    # --- Étape 5 : Robustesse ---
    print("\n[5/5] Évaluation de la robustesse...")
    robustness = evaluate_robustness(y_true, y_pred)
    print_robustness_metrics(robustness)

    # --- Rapport final ---
    report = generate_report(perf, timing, memory_cmp, robustness)
    print_summary(report)

    # Export JSON (utile pour le rapport écrit et les graphiques)
    report_path = "kws_evaluation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
    print(f"\n  Rapport exporté → {report_path}")
    print(f"\n{'='*60}\n")

    return report


if __name__ == "__main__":
    main()