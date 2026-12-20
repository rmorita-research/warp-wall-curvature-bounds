"""Run every check from the repository root; one log per script in logs/.
    python run_all.py            everything (the numerics/ runs take most of the time)
    python run_all.py --quick    skip the slow numerical runs of numerics/, verify/r32/even*.py and geodesic/ (needs jax)
"""
import subprocess, sys, os, time
ROOT = os.path.dirname(os.path.abspath(__file__)); LOGS = os.path.join(ROOT, 'logs'); os.makedirs(LOGS, exist_ok=True)
D, E, F, R = 'verify/thmD_r25/', 'verify/thmE_r27/', 'verify/thmF_r29/', 'verify/r32/'
FIRST = ['curvature/curv.py', 'curvature/einst.py']          # regenerate curvature/RG.pkl, used by everything below
MAIN = ['verify/r53/tail_allsegments.py', 'verify/headline.py', F+'constF4.py', F+'checkF.py', F+'f6new.py', F+'f6adv.py 0', F+'f6adv.py 1', F+'planar.py',
        'verify/testB.py', 'verify/testC.py', 'verify/constC.py', 'verify/compC.py', 'verify/localA.py', 'verify/sampled.py', 'verify/etaalc.py',
        'verify/crude3d.py', 'verify/chain3d.py',
        D+'ptest_ind.py 7 sphere', D+'ptest_ind.py 7 general', D+'gcheck.py', D+'lip.py', D+'cs_ind.py', D+'cs_an.py', D+'tab.py', D+'gen26.py 3.339', D+'cneg.py',
        D+'run26.py 1 3.339', D+'run26b.py 1 3.339', D+'run26b.py 0 3.339',
        E+'cs_cert2.py', E+'fcheck.py', *[E+'thmE_ind.py %s 3.339' % c for c in (1, 2, 5, 30)], R+'thmE_v.py 1 3.339',
        'verify/timedep/delta.py', 'verify/timedep/pureg.py', R+'check.py', R+'etastar.py', R+'pieces.py', R+'smoothcheck.py', R+'ident3d_grid.py', 'verify/thmA_numeric.py', 'verify/r33/cs_rigorous.py', 'verify/r48/r28_tail_local.py', 'verify/r49/tail_eta.py', 'verify/r49/edge_depth.py', 'verify/r49/tail_frozen_D.py', 'verify/r50/edge_cont.py', 'verify/r50/tail_seg.py', 'verify/r51/axis_jets.py', 'verify/r51/witnesses.py', 'verify/r52/axis_inside.py', 'verify/r33/segment_curv.py', 'verify/r34/cutoff_flux.py', 'verify/r35/monopole.py scaled', 'verify/r35/jwall.py', 'verify/r36/monopole_limit.py', 'verify/r37/timedep_counter.py', 'verify/r41/flux_check.py', 'verify/r41/diamond_estimate.py', 'verify/r42/edge_direct.py', 'verify/r44/tail_diamond.py']
import importlib.util
GEO = ['geodesic/geodesic_lambda_refine.py', 'geodesic/geodesic_pointwise_compare.py'] if importlib.util.find_spec('jax') else []
if not GEO: print('jax not installed: skipping geodesic/ (pip install "jax[cpu]")')
SLOW = GEO + ['verify/r51/conv_all.py', 'verify/r52/ripple4_cont.py', 'verify/r52/cert_full.py', 'verify/r50/phik_chain.py 0 5 10 20 50 100', 'verify/r48/table_pairs_even.py', 'verify/r47/tests/test_fronts27.py curvature/RG.pkl', 'verify/r47/tests/test_rays27.py curvature/RG.pkl verify/r45/table_pairs.json', 'verify/r47/nvar27.py curvature/RG.pkl verify/r45/table_pairs.json 2000 100', 'verify/r46/nvar_ball.py', 'verify/r46/r44_pairs.py', 'verify/r45/table_pairs.py', 'verify/r45/tight_selected.py', 'verify/r45/edge_shallow.py', 'verify/r44/table_diamond.py', 'verify/r44/edge_threshold.py', 'verify/r43/diamond_bestpair.py', 'verify/r43/edge_adm/edge_adm.py', 'verify/r40/derive_T.py verify/r40/T_regen.pkl', 'verify/r40/compare_T.py verify/r40/T_regen.pkl', 'verify/r40/check_T.py', 'verify/r40/tail_moving_rigorous.py 10 40', 'verify/r40/tail_moving_rigorous.py --recheck verify/r40/result_10.pkl', 'verify/r39/moving_tail.py', 'verify/r39/equator_bound.py ex', 'verify/r39/equator_bound.py ez', 'verify/r38/derive_P.py verify/r38/P_regen.pkl', 'verify/r38/compare_P.py verify/r38/P_regen.pkl', 'verify/r38/tail_rigorous.py', 'verify/r38/consistency.py', 'verify/r35/adm_lapse.py', 'verify/r35/monopole.py dense', 'verify/r35/edge_share.py cos2_mu0.01,bump1,bump0.3 0.5,2', 'geodesic/ko/ko_lambda.py bump2 0 0.1', 'geodesic/ko/ko_lambda.py alc2 0 0.1', 'numerics/runs.py', 'numerics/more.py', 'numerics/conv.py', R+'even.py', R+'even2.py', 'figures/figdata.py']
LAST = ['figures/makefigs.py']
todo = FIRST + MAIN + ([] if '--quick' in sys.argv else SLOW) + LAST
env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1'); bad = 0
for job in todo:
    script, *args = job.split(); t = time.time()
    p = subprocess.run([sys.executable, '-u', script, *args], cwd=ROOT, env=env, capture_output=True)
    with open(os.path.join(LOGS, job.replace('/', '__').replace(' ', '_') + '.log'), 'wb') as fh: fh.write(p.stdout + p.stderr)
    bad += p.returncode != 0
    print('%-5s %6.0f s  %s' % ('ok' if p.returncode == 0 else 'FAIL', time.time()-t, job), flush=True)
print('%d scripts, %d failed' % (len(todo), bad)); sys.exit(bad > 0)
