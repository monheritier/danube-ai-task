import json
from collections import defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# 0. Load

with open("work_fields.json", encoding="utf-8") as f:
    fields = json.load(f)

ids    = [f["correlationMatrixId"] for f in fields]
id_set = set(ids)
n      = len(ids)


# SIGNAL 1 — ISCO-08-inspired Occupation Hierarchy
#
# Each field is placed in a 3-level tree (MAJOR.SUBMAJOR.MINOR) modelled after
# the ILO's ISCO-08 standard, adapted to these 180 fields.
# Fields may belong to multiple nodes (cross-domain roles).
#
# Tree-distance similarity:
#   same MINOR   → 1.00  (same narrow occupation group)
#   same SUBMAJOR → 0.60  (same broad occupation category)
#   same MAJOR   → 0.25  (same occupational domain)
#   no common    → 0.00
#
# We take MAX over all cross-field node-pair combinations to handle multi-node fields.

HIERARCHY = {
    # ── MAJOR 1: IT & TECHNOLOGY ─────────────────────────────────────────────
    "1.1.1_sw_dev":      ["w_swe","w_emb","w_dbde","w_aadm","w_aana","w_seng"],
    "1.1.2_sw_arch":     ["w_ar","w_syen","w_sysa","w_info","w_seng"],
    "1.1.3_it_ops":      ["w_sadm","w_nwa","w_nwde","w_hw","w_cc","w_itman","w_maint","w_aadm","w_dba"],
    "1.1.4_it_mgmt":     ["w_itqm","w_itcon","w_itpm","w_itman"],
    "1.1.5_data":        ["w_dwh","w_dbde","w_ana","w_aana","w_dba","w_math"],
    "1.1.6_ebus":        ["w_ebus","w_onlma","w_web","w_prod"],
    # ── MAJOR 2: ENGINEERING ─────────────────────────────────────────────────
    "2.1.1_mech_eng":    ["w_mash","w_const","w_plant","w_faben","w_monta","w_syen","w_cad"],
    "2.1.2_elec_eng":    ["w_elec","w_hw","w_emb","w_energ","w_sete"],
    "2.1.3_civil_eng":   ["w_const","w_mate","w_heet","w_arch","w_siteman","w_archi",
                          "w_civil","w_street","w_craft","w_statics"],
    "2.1.4_auto_eng":    ["w_autom","w_auto","w_mash"],
    "2.2.1_tele_eng":    ["w_tele","w_nwa","w_nwde","w_hw"],
    "2.2.2_safety_eng":  ["w_safety","w_qm","w_envir","w_itqm"],
    "2.2.3_process_eng": ["w_faben","w_scie","w_synth","w_upstream","w_space","w_cad"],
    "2.2.4_design_eng":  ["w_cad","w_const","w_desig","w_room","w_archi"],
    # ── MAJOR 3: SCIENCE & RESEARCH ──────────────────────────────────────────
    "3.1.1_nat_sci":     ["w_natur","w_phys","w_chem","w_bio","w_scie","w_optic","w_math"],
    "3.1.2_lab_sci":     ["w_lab","w_klifo","w_pharm","w_phar","w_medte","w_rese"],
    "3.1.3_env_sci":     ["w_envir","w_waste","w_agri","w_anim","w_bio","w_upstream"],
    "3.2.1_med_sci":     ["w_doc","w_medic","w_klifo","w_medte","w_dent","w_rese"],
    "3.2.2_med_care":    ["w_nurse","w_medas","w_sani","w_ther","w_veter","w_hospital"],
    "3.2.3_pharma":      ["w_phar","w_pharm","w_lab","w_klifo"],
    # ── MAJOR 4: BUSINESS & FINANCE ──────────────────────────────────────────
    "4.1.1_accounting":  ["w_acco","w_payr","w_book","w_audit","w_tax","w_rev"],
    "4.1.2_finance":     ["w_bank","w_asset","w_sectr","w_insu","w_insum","w_riskm","w_inves"],
    "4.1.3_controlling": ["w_cont","w_audit","w_riskm","w_ana"],
    "4.2.1_mgmt":        ["w_con","w_busan","w_org","w_proce","w_ana","w_pm","w_riskm",
                          "w_top","w_hospital"],
    "4.2.2_pm":          ["w_pm","w_proce","w_org","w_scm","w_itqm","w_itpm","w_event"],
    "4.3.1_law":         ["w_advoc","w_tax","w_judi","w_rev","w_recht","w_notar"],
    "4.3.2_real_estate": ["w_immo","w_room","w_const","w_house","w_faci"],
    # ── MAJOR 5: SALES & MARKETING ───────────────────────────────────────────
    "5.1.1_sales":       ["w_sale","w_sain","w_keyacc","w_whole","w_impo","w_expo",
                          "w_retai","w_safo","w_sama","w_presa"],
    "5.1.2_retail":      ["w_retai","w_cust","w_rece","w_whole","w_home"],
    "5.1.3_cust_svc":    ["w_cust","w_cc","w_sain","w_whkus","w_presa"],
    "5.2.1_marketing":   ["w_mark","w_adve","w_mare","w_onlma","w_pr","w_comm","w_prod","w_event"],
    "5.2.2_pr_comm":     ["w_comm","w_pr","w_jour","w_publ","w_edito"],
    # ── MAJOR 6: HR, ADMIN & OPERATIONS ──────────────────────────────────────
    "6.1.1_hr":          ["w_pers","w_hrdev","w_recru","w_train","w_whkus","w_org","w_pera"],
    "6.1.2_admin":       ["w_offi","w_secr","w_ass","w_arch","w_trans","w_admin","w_busi","w_munic"],
    "6.2.1_logistics":   ["w_scm","w_ware","w_frei","w_impo","w_expo","w_deli","w_purch",
                          "w_propur","w_whole","w_techpur"],
    "6.2.2_purchasing":  ["w_purch","w_propur","w_scm","w_impo","w_expo","w_techpur"],
    "6.3.1_qm":          ["w_qm","w_itqm","w_safety","w_proce"],
    "6.3.2_facility":    ["w_faci","w_clean","w_heet","w_immo","w_house","w_maint"],
    # ── MAJOR 7: CREATIVE & MEDIA ────────────────────────────────────────────
    "7.1.1_design":      ["w_graph","w_web","w_modes","w_room","w_illumi","w_desig","w_cad"],
    "7.1.2_media":       ["w_film","w_music","w_stage","w_phot","w_hand","w_muse"],
    "7.1.3_publishing":  ["w_publ","w_edito","w_tred","w_trans","w_jour","w_bibl","w_hist"],
    # ── MAJOR 8: TRADES & CRAFTS ─────────────────────────────────────────────
    "8.1.1_metalwork":   ["w_metal","w_tool","w_mash","w_const","w_monta","w_autom","w_auto"],
    "8.1.2_woodwork":    ["w_wood","w_const","w_mate","w_craft"],
    "8.1.3_textile":     ["w_textil","w_modes","w_beaut"],
    "8.2.1_construction":["w_const","w_mate","w_heet","w_stone","w_siteman","w_plant",
                          "w_civil","w_street","w_craft","w_statics","w_archi"],
    "8.2.2_fabrication": ["w_fabr","w_monta","w_metal","w_food","w_wood","w_synth"],
    "8.3.1_services":    ["w_clean","w_waste","w_secu","w_home","w_faci"],
    # ── MAJOR 9: EDUCATION & SOCIAL ──────────────────────────────────────────
    "9.1.1_education":   ["w_train","w_hrdev","w_whkig","w_whkus","w_whuni","w_bibl","w_educ"],
    "9.1.2_social":      ["w_soci","w_nurse","w_ther","w_whkig","w_relig","w_sport","w_sani"],
    "9.2.1_security":    ["w_secu","w_defe","w_safety"],
    "9.2.2_gastro":      ["w_gast","w_food","w_tour","w_beaut","w_hote","w_event"],
    "9.3.1_public":      ["w_munic","w_defe","w_judi","w_recht","w_secu"],
    "9.3.2_research":    ["w_rese","w_natur","w_bio","w_klifo","w_math","w_hist"],
}

def _parse_node(key: str) -> tuple:
    """Parse '1.2.3_label' → (1, 2, 3)."""
    return tuple(int(x) for x in key.split("_")[0].split("."))

# Map each field to the set of hierarchy nodes it belongs to
field_nodes: dict[str, set] = defaultdict(set)
for key, members in HIERARCHY.items():
    node = _parse_node(key)
    for fid in members:
        if fid in id_set:
            field_nodes[fid].add(node)

def hierarchy_sim(id1: str, id2: str) -> float:
    """Tree-distance similarity: MAX over all cross-field node pairs."""
    n1 = field_nodes.get(id1, set())
    n2 = field_nodes.get(id2, set())
    if not n1 or not n2:
        return 0.0
    best = 0.0
    for a in n1:
        for b in n2:
            if   a      == b:      best = max(best, 1.00)
            elif a[:2]  == b[:2]:  best = max(best, 0.60)
            elif a[0]   == b[0]:   best = max(best, 0.25)
    return best



# SIGNAL 2 — Concept Fingerprint
#
# Each field is mapped to a set of ~80 semantic concept labels.
# similarity(A, B) = Jaccard(concepts(A), concepts(B))
#
# Language-agnostic: "Buchhaltung" and "Accountancy" both map to
# {"accounting", "financial"} so they score highly despite sharing no tokens.

CONCEPTS = {
    "software":       {"w_swe","w_ar","w_emb","w_itcon","w_cc","w_aadm","w_aana","w_ebus","w_seng","w_maint"},
    "database":       {"w_dbde","w_dwh","w_info","w_sysa","w_aana","w_dba"},
    "network":        {"w_nwa","w_nwde","w_tele","w_hw","w_emb","w_sadm"},
    "systems":        {"w_sadm","w_syen","w_sysa","w_ar","w_itman","w_swe","w_seng"},
    "it_quality":     {"w_itqm","w_qm","w_ar","w_swe","w_itpm"},
    "digital":        {"w_web","w_ebus","w_onlma","w_graph","w_film","w_prod"},
    "mechanical":     {"w_mash","w_const","w_plant","w_faben","w_monta","w_autom","w_auto","w_tool","w_cad"},
    "electrical":     {"w_elec","w_hw","w_emb","w_energ","w_sete","w_tele"},
    "construction":   {"w_const","w_mate","w_heet","w_room","w_arch","w_siteman","w_stone",
                       "w_wood","w_archi","w_civil","w_street","w_craft","w_statics"},
    "manufacturing":  {"w_fabr","w_monta","w_metal","w_tool","w_wood","w_food","w_textil","w_synth"},
    "process_eng":    {"w_faben","w_proce","w_scm","w_qm","w_safety","w_upstream","w_synth"},
    "design_eng":     {"w_cad","w_desig","w_archi","w_room","w_const","w_graph"},
    "biology":        {"w_bio","w_natur","w_klifo","w_lab","w_envir","w_anim","w_rese"},
    "chemistry":      {"w_chem","w_lab","w_phar","w_pharm","w_natur","w_scie","w_synth"},
    "physics":        {"w_phys","w_optic","w_elec","w_natur","w_scie","w_space","w_math"},
    "research":       {"w_klifo","w_lab","w_natur","w_bio","w_hist","w_scie","w_rese","w_math"},
    "environment":    {"w_envir","w_waste","w_agri","w_anim","w_natur","w_bio","w_upstream"},
    "patient_care":   {"w_nurse","w_medas","w_sani","w_ther","w_soci","w_medic","w_hospital"},
    "clinical":       {"w_doc","w_medic","w_klifo","w_dent","w_medte","w_sani","w_hospital"},
    "pharma":         {"w_phar","w_pharm","w_lab","w_klifo","w_chem"},
    "medical_tech":   {"w_medte","w_optic","w_dent","w_lab"},
    "accounting":     {"w_acco","w_payr","w_book","w_audit","w_tax","w_cont","w_rev"},
    "banking":        {"w_bank","w_asset","w_sectr","w_insu","w_insum","w_riskm","w_inves"},
    "financial":      {"w_acco","w_bank","w_audit","w_tax","w_payr","w_cont","w_book","w_riskm","w_insu","w_inves"},
    "risk":           {"w_riskm","w_insu","w_insum","w_audit","w_cont","w_secu"},
    "strategy":       {"w_con","w_busan","w_mark","w_pm","w_ana","w_itcon","w_top","w_prod"},
    "management":     {"w_pm","w_org","w_proce","w_con","w_busan","w_itman","w_siteman",
                       "w_top","w_sama","w_hospital","w_itpm","w_event"},
    "consulting":     {"w_con","w_itcon","w_tax","w_advoc","w_hrdev","w_ana","w_pera"},
    "analysis":       {"w_ana","w_aana","w_sysa","w_mare","w_cont","w_riskm","w_itqm","w_math"},
    "sales":          {"w_sale","w_sain","w_keyacc","w_retai","w_whole","w_impo","w_expo",
                       "w_cust","w_safo","w_sama","w_presa"},
    "marketing":      {"w_mark","w_adve","w_mare","w_onlma","w_pr","w_comm","w_ebus","w_prod","w_event"},
    "customer":       {"w_cust","w_cc","w_whkus","w_sain","w_retai","w_rece","w_presa"},
    "communication":  {"w_comm","w_pr","w_jour","w_trans","w_tred","w_edito","w_publ"},
    "human_resources":{"w_pers","w_hrdev","w_recru","w_train","w_org","w_pera"},
    "training":       {"w_train","w_hrdev","w_whkus","w_whkig","w_whuni","w_sport","w_educ"},
    "administration": {"w_offi","w_secr","w_ass","w_arch","w_org","w_rece","w_admin","w_busi","w_munic"},
    "logistics":      {"w_scm","w_ware","w_frei","w_deli","w_purch","w_propur","w_whole",
                       "w_impo","w_expo","w_techpur"},
    "supply_chain":   {"w_scm","w_purch","w_propur","w_ware","w_frei","w_impo","w_expo","w_techpur"},
    "transport":      {"w_frei","w_deli","w_autom","w_auto","w_ware","w_space"},
    "design":         {"w_graph","w_web","w_modes","w_room","w_illumi","w_phot","w_desig","w_cad"},
    "media":          {"w_film","w_music","w_stage","w_phot","w_hand","w_jour","w_edito","w_muse"},
    "publishing":     {"w_publ","w_edito","w_tred","w_jour","w_bibl","w_trans"},
    "metalwork":      {"w_metal","w_tool","w_mash","w_autom","w_monta","w_fabr"},
    "crafts":         {"w_wood","w_stone","w_textil","w_metal","w_autom","w_heet","w_craft"},
    "social_work":    {"w_soci","w_nurse","w_ther","w_whkig","w_relig","w_beaut","w_home"},
    "education_field":{"w_whkig","w_train","w_whuni","w_bibl","w_hrdev","w_whkus","w_educ"},
    "security_field": {"w_secu","w_defe","w_safety","w_nwa","w_munic"},
    "legal":          {"w_advoc","w_tax","w_judi","w_rev","w_recht","w_notar"},
    "real_estate":    {"w_immo","w_room","w_const","w_heet","w_clean","w_house","w_faci"},
    "gastronomy":     {"w_gast","w_food","w_tour","w_beaut","w_clean","w_hote","w_event"},
    "agri_nature":    {"w_agri","w_anim","w_envir","w_bio","w_natur"},
    "sport_wellness": {"w_sport","w_beaut","w_ther","w_sani"},
    "archive_doc":    {"w_arch","w_bibl","w_trans","w_tred","w_hist","w_muse"},
    "funeral":        {"w_bestatt","w_relig","w_soci"},
    "journalism":     {"w_jour","w_edito","w_comm","w_publ","w_tred","w_trans"},
    "automotive":     {"w_auto","w_autom","w_mash","w_elec","w_sete"},
    "dental":         {"w_dent","w_medic","w_medte","w_lab"},
    "museum":         {"w_muse","w_hist","w_bibl","w_hand","w_arch"},
    "recruitment":    {"w_recru","w_pers","w_hrdev","w_whkus","w_org","w_pera"},
    "judiciary":      {"w_judi","w_advoc","w_rev","w_recht","w_notar"},
    "history":        {"w_hist","w_muse","w_bibl","w_arch"},
    "export_import":  {"w_expo","w_impo","w_scm","w_whole","w_frei"},
    "controlling":    {"w_cont","w_acco","w_audit","w_riskm","w_ana"},
    "mathematics":    {"w_math","w_phys","w_scie","w_natur","w_ana","w_insum","w_rese"},
    "aviation":       {"w_space","w_faben","w_mash","w_elec","w_upstream"},
    "plastics":       {"w_synth","w_chem","w_fabr","w_scie"},
    "product_mgmt":   {"w_prod","w_busan","w_mark","w_ebus","w_pm","w_itcon"},
    "facility_mgmt":  {"w_faci","w_clean","w_immo","w_house","w_heet","w_maint"},
    "event_mgmt":     {"w_event","w_mark","w_comm","w_pm","w_tour","w_gast"},
    "it_pm":          {"w_itpm","w_pm","w_itqm","w_itman","w_swe","w_ar"},
    "public_sector":  {"w_munic","w_defe","w_judi","w_secu","w_recht"},
    "hotel":          {"w_hote","w_gast","w_tour","w_rece","w_beaut"},
    "home_services":  {"w_home","w_clean","w_faci","w_beaut","w_soci"},
    "investment":     {"w_inves","w_asset","w_bank","w_riskm","w_sectr"},
    "notary":         {"w_notar","w_advoc","w_judi","w_recht"},
    "office_admin":   {"w_admin","w_busi","w_offi","w_secr","w_ass","w_rece"},
    "presale":        {"w_presa","w_sale","w_cust","w_cc","w_sain","w_keyacc"},
    "software_eng":   {"w_seng","w_swe","w_ar","w_itqm","w_emb"},
    "db_admin":       {"w_dba","w_dbde","w_sadm","w_dwh","w_maint"},
    "tech_purchase":  {"w_techpur","w_purch","w_propur","w_scm","w_faben"},
    "top_mgmt":       {"w_top","w_con","w_busan","w_org","w_pm","w_sama"},
    "sales_mgmt":     {"w_sama","w_sale","w_keyacc","w_top","w_org"},
    "school":         {"w_educ","w_train","w_whkig","w_whuni","w_bibl"},
    "civil_eng":      {"w_civil","w_archi","w_const","w_statics","w_siteman","w_street"},
    "building_craft": {"w_craft","w_const","w_stone","w_wood","w_metal","w_street"},
    "hospital_mgmt":  {"w_hospital","w_medic","w_nurse","w_top","w_org"},
    "hr_consulting":  {"w_pera","w_pers","w_hrdev","w_recru","w_con"},
    "upstream_eng":   {"w_upstream","w_faben","w_space","w_scie","w_envir"},
    "property":       {"w_house","w_immo","w_faci","w_room","w_clean"},
    "industrial_des": {"w_desig","w_cad","w_graph","w_mash","w_modes"},
}

concept_sets = {fid: {c for c, members in CONCEPTS.items() if fid in members}
                for fid in ids}

def concept_sim(id1: str, id2: str) -> float:
    """Jaccard similarity over concept sets."""
    c1, c2 = concept_sets[id1], concept_sets[id2]
    if not c1 and not c2:
        return 0.0
    return len(c1 & c2) / len(c1 | c2)



# SIGNAL 3 — Bilingual TF-IDF (word + character n-grams)
#
# Two TfidfVectorizer matrices are combined:
#   word (1,2)-grams  : direct lexical overlap + common bigrams
#   char_wb (3,5)-grams: handles German compounds ("Maschinenbau"/"Baustoff-Technik"
#                         both contain "bau"; "Softwareentwicklung"/"Softwarearchitektur"
#                         share "software")
# Both German and English labels are concatenated per field.

texts = [f"{row['nameEn']} {row['nameDe']}" for row in fields]

_vec_word = TfidfVectorizer(analyzer="word",    ngram_range=(1, 2), sublinear_tf=True, min_df=1)
_vec_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)
_cos_word = cosine_similarity(_vec_word.fit_transform(texts))
_cos_char = cosine_similarity(_vec_char.fit_transform(texts))
tfidf_cos = 0.5 * _cos_word + 0.5 * _cos_char   # equal blend



# Ensemble: weighted combination
#
# Weights (50 / 30 / 20) rationale:
#   - Hierarchy dominates: it encodes structured ISCO-level domain knowledge
#     and should drive the result for clearly co-domain pairs.
#   - Concept fingerprint bridges the language gap and cross-domain roles.
#   - TF-IDF is a deterministic safety net for fields not fully covered above.

W1, W2, W3 = 0.50, 0.30, 0.20

sim = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        sim[i, j] = (W1 * hierarchy_sim(ids[i], ids[j])
                   + W2 * concept_sim(ids[i], ids[j])
                   + W3 * float(tfidf_cos[i, j]))



# C2 — Top-10 neighbour selection via greedy quota
#
# All upper-triangle pairs with score > THRESHOLD are sorted descending.
# A pair (i, j) is accepted only if BOTH endpoints still have budget < TOP_K.
# This guarantees every field has ≤ TOP_K neighbours while always preferring
# the highest-scoring pairs globally.
#
# Sort key: (ensemble_score, char_tfidf_score, -i, j) — fully deterministic;
# the char_tfidf secondary key breaks score ties without changing semantics.

TOP_K     = 10
THRESHOLD = 0.05   # explicitly declared; entries at/below this are excluded

candidates = sorted(
    [(sim[i, j], tfidf_cos[i, j], i, j)
     for i in range(n) for j in range(i + 1, n)
     if sim[i, j] > THRESHOLD],
    key=lambda x: (x[0], x[1]),
    reverse=True,
)

budget   = defaultdict(int)
selected = []   # (score, i, j)

for score, _tfidf, i, j in candidates:
    if budget[i] < TOP_K and budget[j] < TOP_K:
        selected.append((float(score), i, j))
        budget[i] += 1
        budget[j] += 1


# C4 — Value assignment: global percentile rank → integer 1–10

unique_scores = sorted(set(score for score, _, _ in selected), reverse=True)
score_to_value = {
    s: max(1, min(10, round(10 - (rank / max(1, len(unique_scores) - 1)) * 9)))
    for rank, s in enumerate(unique_scores)
}

# Build output

output = []

# C3 — Diagonal: all 180 self-entries, value=10, score=1.0
for i in range(n):
    output.append({"code1": ids[i], "code2": ids[i], "value": 10, "score": 1.0})

# C1 + C2 — Off-diagonal upper triangle
for score, i, j in sorted(selected, key=lambda x: (x[1], x[2])):
    output.append({
        "code1":  ids[i],
        "code2":  ids[j],
        "value":  score_to_value[score],
        "score":  round(score, 6),
    })

with open("correlation_matrix.json", "w", encoding="utf-8") as f:
    json.dump(output, f, indent=2, ensure_ascii=False)



# Validation + stats

from collections import Counter

off = [e for e in output if e["code1"] != e["code2"]]
nbr_cnt = defaultdict(int)
for e in off:
    nbr_cnt[e["code1"]] += 1
    nbr_cnt[e["code2"]] += 1

zero_nbr = [fid for fid in ids if nbr_cnt[fid] == 0]

print(f"Fields             : {n}")
print(f"Threshold          : {THRESHOLD}")
print(f"Off-diagonal pairs : {len(off)}")
print(f"Total entries      : {len(output)}")
print(f"Max neighbours     : {max(nbr_cnt.values(), default=0)}")
print(f"Fields with 0 nbrs : {len(zero_nbr)}")
print(f"Score range        : [{min(e['score'] for e in off):.4f}, {max(e['score'] for e in off):.4f}]")
print(f"Value distribution : {dict(sorted(Counter(e['value'] for e in off).items()))}")

print("\nSanity checks (score | expected direction):")
checks = [
    ("w_seng",  "w_swe",   "Software Eng ↔ Software Dev         HIGH "),
    ("w_acco",  "w_book",  "Accountancy  ↔ Accounting           HIGH "),
    ("w_archi", "w_civil", "Building Arch ↔ Civil Eng           HIGH "),
    ("w_math",  "w_phys",  "Mathematics  ↔ Physics              HIGH "),
    ("w_sale",  "w_safo",  "Sales        ↔ Sales Field Service  HIGH "),
    ("w_doc",   "w_medic", "Med. Science ↔ Physicians           HIGH "),
    ("w_swe",   "w_elec",  "Software Dev ↔ Electrical Eng       LOW  "),
    ("w_gast",  "w_swe",   "Gastronomy   ↔ Software Dev         ZERO "),
]
idx_map = {cid: i for i, cid in enumerate(ids)}
for id1, id2, label in checks:
    if id1 in idx_map and id2 in idx_map:
        i, j = idx_map[id1], idx_map[id2]
        s = float(sim[min(i,j), max(i,j)])
        print(f"  {label}: {s:.4f}")

# Monotonicity check
violations = 0
field_pairs = defaultdict(list)
for e in off:
    field_pairs[e["code1"]].append((e["score"], e["value"]))
    field_pairs[e["code2"]].append((e["score"], e["value"]))
for fid, pairs in field_pairs.items():
    pairs.sort(reverse=True)
    for k in range(len(pairs)-1):
        if pairs[k][1] < pairs[k+1][1]:
            violations += 1
print(f"\nMonotonicity violations (higher score → lower value): {violations}")
