import json, sys
G = json.load(open("analysis/out/clinical_measures_b.json")); F = json.load(open("analysis/out/clinical_measures_c.json"))
OUT = sys.argv[1]
f2 = lambda x: ("$-$" if x < 0 else "") + "%.2f" % abs(x)
f1 = lambda x: ("$-$" if x < 0 else "$+$" if x > 0 else "") + "%.1f" % abs(x)
pp = lambda p: "$<0.001$" if p < 0.001 else "%.3f" % p if p < 0.01 else "%.2f" % p
ci2 = lambda c: "[%s, %s]" % (f2(c[0]), f2(c[1]))
g, r = G["rem"], F["rem"]
L = [r"\begin{tabular}{@{}lrll@{}}", r"\toprule", r"Analysis & $n$ & Estimate [95\% CI] & $p$ \\", r"\midrule",
     r"\multicolumn{4}{@{}l}{\emph{REM sensitivity and $\Delta$EMG (Spearman $\rho$)}}\\",
     r"All eligible recordings ($%d$ patients) & $%d$ & %s %s & %s \\" % (r["n_patients_all"], r["n_all"], f2(r["rho_all"]), ci2(r["rho_all_ci"]), pp(g["p"])),
     r"Earliest eligible recording per patient & $%d$ & %s %s & %s \\" % (r["earliest_eligible"]["n"], f2(r["earliest_eligible"]["rho"]), ci2(r["earliest_eligible"]["rho_ci"]), pp(r["earliest_eligible"]["p"])),
     r"Earliest recording overall, if eligible & $%d$ & %s & %s \\" % (g["first_night"]["n"], f2(g["first_night"]["rho"]), pp(g["first_night"]["p"])),
     r"Partial, adjusted for age and REM proportion & $%d$ & %s & %s \\" % (g["n"], f2(g["partial_age_rem"][0]), pp(g["partial_age_rem"][1])),
     r"Partial, additionally adjusted for AHI & $%d$ & %s & %s \\" % (g["partial_age_rem_ahi"]["n"], f2(g["partial_age_rem_ahi"]["rho"]), pp(g["partial_age_rem_ahi"]["p"])),
     r"Respiratory subset ($%d$ patients), unfiltered $\Delta$EMG & $%d$ & %s %s & %s \\" % (r["n_patients_subset"], r["n_subset"], f2(r["rho_unfiltered_same_subset"]), ci2(r["rho_unfiltered_same_subset_ci"]), pp(r["p_unfiltered_same_subset"])),
     r"Respiratory subset, onset-adjacent epochs excluded & $%d$ & %s %s & %s \\" % (r["n_subset"], f2(r["rho_filtered"]), ci2(r["rho_filtered_ci"]), pp(r["p_filtered"])),
     r"\quad Difference, excluded minus unfiltered & $%d$ & %s %s & \\" % (r["n_subset"], f2(r["rho_filtered"] - r["rho_unfiltered_same_subset"]), ci2(r["diff_filtered_minus_unfiltered_ci"])),
     r"REM-proportion bias and $\Delta$EMG & $%d$ & %s & %s \\" % (G["fix"]["n"], f2(G["fix"]["rem_bias_rho"][0]), pp(G["fix"]["rem_bias_rho"][1])),
     r"\addlinespace[2pt]\multicolumn{4}{@{}l}{\emph{Split at the sample median of $\Delta$EMG (not a clinical threshold)}}\\",
     r"REM sensitivity, mean (median), high vs.\ low & $%d$ & %.2f (%.2f) vs.\ %.2f (%.2f) & %s \\" % (g["n"], g["median_split"]["mean_sens_high"], g["median_split"]["median_sens_high"], g["median_split"]["mean_sens_low"], g["median_split"]["median_sens_low"], pp(g["median_split"]["p"])),
     r"REM-proportion bias, high vs.\ low (points) & $%d$ & %s vs.\ %s & %s \\" % (g["n"], f1(G["fix"]["rem_bias_high"]), f1(G["fix"]["rem_bias_low"]), pp(G["fix"]["rem_bias_p"])),
     r"Recordings with REM sensitivity $<0.15$ & $%d$ & $\Delta$EMG $<0$ in $%d$ & \\" % (g["very_low_sens"]["n"], g["very_low_sens"]["emg_below_0"]),
     r"\addlinespace[2pt]\multicolumn{4}{@{}l}{\emph{Error rate (\%) adjacent to vs.\ away from an expert stage change}}\\"]
pc = lambda x: "%.1f" % (100 * x)
pci = lambda c: "[%.1f, %.1f]" % (100 * c[0], 100 * c[1])
for lab, nm in (("all", "All stages"), ("W", "Wake"), ("N1", "N1"), ("N2", "N2"), ("N3", "N3"), ("REM", "REM")):
    t = G["transition_errors"][lab]
    L.append(r"%s & & %s %s vs.\ %s %s & \\" % (nm, pc(t["adjacent_error"]), pci(t["adjacent_error_ci"]), pc(t["stable_error"]), pci(t["stable_error_ci"])))
t = F["transition_errors_gap_check"]["gap_aware_excl_gap_neighbours"]
L.append(r"All stages, no comparison across unscored gaps & & %s %s vs.\ %s %s & \\" % (pc(t["adjacent_error"]), pci(t["adjacent_error_ci"]), pc(t["stable_error"]), pci(t["stable_error_ci"])))
b0, b1 = F["rem_boundary_gap_check"]["compressed"], F["rem_boundary_gap_check"]["runs_split_at_gaps"]
L.append(r"REM boundary vs.\ interior epochs & $%d$ & %s vs.\ %s & \\" % (g["n"], pc(b0["error_edge"]), pc(b0["error_interior"])))
L.append(r"\quad REM periods split at unscored gaps & $%d$ & %s vs.\ %s & \\" % (g["n"], pc(b1["error_edge"]), pc(b1["error_interior"])))
L += [r"\bottomrule", r"\end{tabular}"]
open(OUT + "/tab_s_remtemp.tex", "w").write("\n".join(L) + "\n")

C = F["calibration_decomposition"]; K = ["TST (min)", "SE (%)", "SOL (min)", "WASO (min)", "N1 (%)", "N3 (%)", "REM (%)"]
nm = {"TST (min)": "TST, min", "SE (%)": "SE, \\%", "SOL (min)": "SOL, min", "WASO (min)": "WASO, min", "N1 (%)": "N1, \\% of TST", "N3 (%)": "N3, \\% of TST", "REM (%)": "REM, \\% of TST"}
M = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
     r" & (i) Automatic & (ii) Automatic & (iii) Recalibrated & (iv) Recalibrated \\",
     r" & & $+$ revealed labels & & $+$ revealed labels \\", r"\midrule",
     r"\multicolumn{5}{@{}l}{\emph{ICC [95\% CI]}}\\"]
for k in K: M.append(nm[k] + " & " + " & ".join("%s %s" % (f2(C[c][k]["icc"]), ci2(C[c][k]["icc_ci"])) for c in ("i", "ii", "iii", "iv")) + r" \\")
M.append(r"\addlinespace[2pt]\multicolumn{5}{@{}l}{\emph{Mean bias [95\% CI]}}\\")
for k in K: M.append(nm[k] + " & " + " & ".join("%s [%s, %s]" % (f1(C[c][k]["bias"]), f1(C[c][k]["bias_ci"][0]), f1(C[c][k]["bias_ci"][1])) for c in ("i", "ii", "iii", "iv")) + r" \\")
M.append(r"\addlinespace[2pt]\multicolumn{5}{@{}l}{\emph{Estimated 95\% limits of agreement}}\\")
for k in K: M.append(nm[k] + " & " + " & ".join("%s to %s" % (f1(C[c][k]["loa"][0]), f1(C[c][k]["loa"][1])) for c in ("i", "ii", "iii", "iv")) + r" \\")
M.append(r"\addlinespace[2pt]\multicolumn{5}{@{}l}{\emph{Without the two recordings with the longest expert SOL (%s and %s\,min), ICC}}\\" % tuple("%.0f" % x for x in C["expert_sol_of_those"]))
for k in ("SOL (min)", "WASO (min)"): M.append(nm[k] + " & " + " & ".join(f2(C[c + "_without_2_long_sol"][k]["icc"]) for c in ("i", "ii", "iii", "iv")) + r" \\")
M += [r"\bottomrule", r"\end{tabular}"]
open(OUT + "/tab_s_calclin.tex", "w").write("\n".join(M) + "\n")
print("tables ok")
