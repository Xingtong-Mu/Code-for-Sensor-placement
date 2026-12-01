import os
for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_name] = '1'

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import cho_factor, cho_solve, qr
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parent
SEED = 0
NAMES = {
    'random': 'Random layout',
    'uniform': 'Uniform',
    'cosine': 'Cosine',
    'deim': 'DEIM',
    'pod_extrema': 'POD extrema',
    'mutual_information': 'Gaussian MI',
    'marginal_variance': 'Gaussian marginal variance',
    'e_optimal': 'E-optimal',
}
DEFAULTS = {
    'sensors': 12,
    'length_scales': [1.2, 0.6, 0.6],
    'ridge': 0.05,
    'model_error_floor': 0.005,
    'ensemble_size': 100,
    'prior_error_std': 0.35,
    'ensemble_std': 0.50,
    'noise_std': 0.02,
    'design_realizations': 3,
    'test_realizations': 10,
    'sensitivity_step': 0.001,
    'shortlist_initial': 8,
    'shortlist_max': 32,
    'max_rounds': 40,
    'max_stagnation': 5,
    'relative_improvement': 1e-5,
    'random_layouts': 30,
}


def rng(*key):
    return np.random.default_rng(np.random.SeedSequence(SEED, spawn_key=tuple(key)))


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plain(value), indent=2), encoding='utf-8')


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError('No rows to write.')
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(plain(rows))


def load_data(path):
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    data['split_idx'] = int(data['split_idx'])
    data['n_taps'] = data['cp_raw'].shape[1]
    data['n_samples'] = len(data['alpha'])
    for key in ('alpha', 'M0', 'Re', 'cp_raw', 'tap_xsc', 'tap_z'):
        if not np.isfinite(data[key]).all():
            raise ValueError('Non-finite input: ' + key)
    ids = np.concatenate([data[key] for key in ('train', 'opt', 'test')])
    np.testing.assert_array_equal(np.sort(ids), np.arange(data['n_samples']))
    if not 0 < data['split_idx'] < data['n_taps']:
        raise ValueError('Invalid upper/lower surface split.')
    return data


def inputs(data, indices, alpha=None):
    indices = np.asarray(indices, dtype=int)
    a = data['alpha'][indices] if alpha is None else np.asarray(alpha)
    return np.column_stack((a, data['M0'][indices], data['Re'][indices]))


def rank01(x):
    if len(x) <= 1:
        return np.zeros(len(x))
    out = np.empty(len(x))
    out[np.argsort(x, kind='mergesort')] = np.arange(len(x)) / (len(x) - 1)
    return out


def cv_folds(data):
    groups = {}
    for i in data['train']:
        key = (round(float(data['alpha'][i]), 4),
               round(float(data['M0'][i]), 6), round(float(data['Re'][i]), 0))
        groups.setdefault(key, []).append(int(i))
    groups = list(groups.values())
    values = np.array([[data[k][g].mean() for k in ('alpha', 'M0', 'Re')] for g in groups])
    score = (rank01(values[:, 0]) + 0.61803398875 * rank01(values[:, 1])
             + 0.38196601125 * rank01(values[:, 2]) + rng(0).normal(0, 1e-6, len(groups)))
    folds = [[] for _ in range(5)]
    for k, g in enumerate(np.argsort(score)):
        folds[k % 5].extend(groups[g])
    return [np.asarray(f, dtype=int) for f in folds if f]


class MaternRidge:
    def __init__(self, scales, ridge):
        self.scales = np.asarray(scales)
        self.ridge = float(ridge)

    @staticmethod
    def kernel(x, y):
        radius = np.sqrt(5) * cdist(x, y)
        return (1 + radius + radius**2 / 3) * np.exp(-radius)

    def fit(self, x, pressure):
        self.center = x.mean(0)
        sd = x.std(0)
        self.scale = np.where(sd > 1e-12, sd, 1.) * self.scales
        self.x_train = (x - self.center) / self.scale
        self.pressure_mean = pressure.mean(0)
        matrix = self.kernel(self.x_train, self.x_train)
        matrix.flat[::len(matrix) + 1] += self.ridge
        self.coefficients = cho_solve(cho_factor(matrix), pressure - self.pressure_mean)
        return self

    def predict(self, x):
        return self.pressure_mean + self.kernel((x-self.center)/self.scale, self.x_train) @ self.coefficients


def train_model(data, config):
    residual = np.empty_like(data['cp_raw'][data['train']])
    positions = {int(i): k for k, i in enumerate(data['train'])}
    for valid in cv_folds(data):
        fit = data['train'][~np.isin(data['train'], valid)]
        fitted = MaternRidge(config['length_scales'], config['ridge']).fit(
            inputs(data, fit), data['cp_raw'][fit])
        residual[[positions[int(i)] for i in valid]] = fitted.predict(inputs(data, valid)) - data['cp_raw'][valid]
    error = np.maximum(residual.std(0, ddof=1), config['model_error_floor'])
    fitted = MaternRidge(config['length_scales'], config['ridge']).fit(
        inputs(data, data['train']), data['cp_raw'][data['train']])
    return fitted, error, residual


class Engine:
    def __init__(self, data, model, model_error, config, design=False,
                 ensemble_size=None, ensemble_std=None, noise_std=None):
        self.data, self.model, self.config = data, model, config
        self.indices = data['opt'] if design else data['test']
        self.bounds = (float(data['alpha'][data['train']].min()),
                       float(data['alpha'][data['train']].max()))
        self.n_noise = config['design_realizations'] if design else config['test_realizations']
        self.ne = config['ensemble_size'] if ensemble_size is None else ensemble_size
        self.spread = config['ensemble_std'] if ensemble_std is None else ensemble_std
        self.noise_std = config['noise_std'] if noise_std is None else noise_std
        stage = 1 if design else 2
        n = len(self.indices)
        self.truth = data['cp_raw'][self.indices]
        self.alpha_true = data['alpha'][self.indices]
        self.prior_means = self.alpha_true + config['prior_error_std'] * rng(stage, 0).normal(size=n)
        self.prior_pressure = model.predict(inputs(data, self.indices, self.prior_means))
        ensembles, forecasts, noises = [], [], []
        for i, idx in enumerate(self.indices):
            a = self.prior_means[i] + self.spread * rng(stage, 1, i).normal(size=self.ne)
            a = np.clip(a, *self.bounds)
            ensembles.append(a)
            forecasts.append(model.predict(inputs(data, np.full(self.ne, idx), a)))
            noises.append(self.noise_std * rng(stage, 2, i).normal(size=(self.n_noise, data['n_taps'])))
        self.alpha_ensembles = np.asarray(ensembles)
        self.pressure_ensembles = np.asarray(forecasts)
        self.noises = np.asarray(noises)
        self.am = self.alpha_ensembles.mean(1)
        self.cm = self.pressure_ensembles.mean(1)
        aa = (self.alpha_ensembles - self.am[:, None]) / np.sqrt(self.ne - 1)
        cc = (self.pressure_ensembles - self.cm[:, None, :]) / np.sqrt(self.ne - 1)
        self.variance = np.sum(aa**2, 1)
        self.cross = np.einsum('ce,cet->ct', aa, cc)
        self.covariance = np.einsum('cet,ceu->ctu', cc, cc)
        self.r = model_error**2 + self.noise_std**2
        self._moments = {}
        self._metrics = {}

    def moments(self, layout):
        key = tuple(sorted(layout))
        ids = np.asarray(key, dtype=int)
        matrix = self.covariance[:, ids][:, :, ids] + np.diag(self.r[ids])[None]
        gain = np.linalg.solve(matrix, self.cross[:, ids, None])[..., 0]
        posterior = np.maximum(self.variance - np.sum(self.cross[:, ids] * gain, 1), 0.)
        return gain, posterior

    def posterior_alpha(self, layout, bias=None):
        ids = np.asarray(layout, dtype=int)
        observed = self.truth[:, None, ids] + self.noises[:, :, ids]
        if bias is not None:
            observed = observed + np.asarray(bias)
        alpha = self.am[:, None] + np.einsum('cs,crs->cr', self.moments(layout)[0],
                                             observed - self.cm[:, None, ids])
        return np.clip(alpha, *self.bounds)

    def predict(self, layout, bias=None):
        if layout is None:
            return (np.repeat(self.prior_means[:, None], self.n_noise, 1),
                    np.repeat(self.prior_pressure[:, None, :], self.n_noise, 1))
        alpha = self.posterior_alpha(layout, bias)
        cp = self.model.predict(inputs(self.data, np.repeat(self.indices, self.n_noise), alpha.ravel()))
        return alpha, cp.reshape(*alpha.shape, -1)

    def metrics(self, layout, eval_taps=None, bias=None):
        key = None if layout is None else tuple(sorted(layout))
        if eval_taps is None and bias is None and key in self._metrics:
            return self._metrics[key]
        alpha, cp = self.predict(layout, bias)
        ids = np.arange(self.data['n_taps']) if eval_taps is None else np.asarray(eval_taps, dtype=int)
        error = cp[:, :, ids] - self.truth[:, None, ids]
        values = float(np.sqrt(np.mean(error**2, -1)).mean()), float(abs(alpha-self.alpha_true[:, None]).mean())
        if eval_taps is None and bias is None:
            self._metrics[key] = values
        return values


def valid(layout, data):
    return (len(set(layout)) == len(layout) and all(0 <= t < data['n_taps'] for t in layout)
            and any(t < data['split_idx'] for t in layout)
            and any(t >= data['split_idx'] for t in layout))


def uniform_layout(data, count=12):
    taps = []
    for side, n in ((np.arange(data['split_idx']), count//2),
                    (np.arange(data['split_idx'], data['n_taps']), count-count//2)):
        core = side[1:-1] if len(side) > 2+n-1 else side
        taps.extend(core[np.linspace(0, len(core)-1, n, dtype=int)])
    return tuple(sorted(map(int, taps)))


def baseline_layout(data, method, count=12):
    if method == 'uniform':
        return uniform_layout(data, count)
    if method == 'random':
        generator = rng(3)
        layouts = []
        while len(layouts) < DEFAULTS['random_layouts']:
            taps = tuple(sorted(map(int, generator.choice(data['n_taps'], count, replace=False))))
            if valid(taps, data):
                layouts.append(taps)
        return layouts
    if method == 'cosine':
        taps = []
        for side, n in ((np.arange(data['split_idx']), count//2),
                        (np.arange(data['split_idx'], data['n_taps']), count-count//2)):
            targets = (1-np.cos(np.linspace(0, np.pi, n)))/2
            _, cols = linear_sum_assignment(abs(targets[:, None]-data['tap_xsc'][side]))
            taps.extend(side[cols])
        return tuple(sorted(map(int, taps)))
    cp = data['cp_raw'][data['train']]
    _, _, vt = np.linalg.svd(cp-cp.mean(0), full_matrices=False)
    basis = vt[:count].T

    def allowed(chosen, tap):
        return len(chosen)+1 < count or valid([*chosen, tap], data)

    if method == 'deim':
        chosen = [int(np.argmax(abs(basis[:, 0])))]
        for k in range(1, count):
            coef = np.linalg.solve(basis[chosen, :k], basis[chosen, k])
            residual = abs(basis[:, k]-basis[:, :k] @ coef)
            candidates = [j for j in range(data['n_taps']) if j not in chosen and allowed(chosen, j)]
            chosen.append(max(candidates, key=lambda j: residual[j]))
    elif method == 'pod_extrema':
        chosen = []
        for k in range(count):
            chosen.append(max((j for j in range(data['n_taps']) if j not in chosen and allowed(chosen, j)),
                              key=lambda j: abs(basis[j, k])))
    elif method in ('mutual_information', 'marginal_variance'):
        covariance = np.cov(cp, rowvar=False) + .02**2 * np.eye(data['n_taps'])

        def conditional(tap, conditioning):
            ids = sorted(conditioning)
            if not ids:
                return covariance[tap, tap]
            c = covariance[tap, ids]
            return covariance[tap, tap] - c @ np.linalg.solve(covariance[np.ix_(ids, ids)], c)

        chosen = []
        for _ in range(count):
            rest = set(range(data['n_taps']))-set(chosen)
            candidates = [j for j in sorted(rest) if allowed(chosen, j)]
            if method == 'mutual_information':
                score = lambda j: conditional(j, chosen)/conditional(j, rest-{j})
            else:
                score = lambda j: covariance[j, j]
            chosen.append(max(candidates, key=score))
    elif method == 'e_optimal':
        _, _, piv = qr(basis.T, pivoting=True, mode='economic')
        chosen = tuple(sorted(map(int, piv[:count])))

        def score(taps):
            return np.linalg.svd(basis[list(taps)], compute_uv=False)[-1]**2/.02**2

        while True:
            candidates = neighbors(chosen, data)
            best = max(candidates, key=score)
            if score(best) <= score(chosen)+1e-10:
                break
            chosen = best
    else:
        raise ValueError(method)
    chosen = tuple(sorted(map(int, chosen)))
    if not valid(chosen, data):
        raise ValueError('Infeasible baseline layout: ' + method)
    return chosen


def neighbors(layout, data):
    selected = set(layout)
    return [trial for removed in layout for added in sorted(set(range(data['n_taps']))-selected)
            if valid(trial := tuple(sorted((selected-{removed}) | {added})), data)]


def pressure_weights(engine):
    alpha = np.clip(engine.prior_means, *engine.bounds)
    step = engine.config['sensitivity_step']
    plus, minus = (engine.model.predict(inputs(engine.data, engine.indices, alpha+d)) for d in (step, -step))
    return np.mean(((plus-minus)/(2*step))**2, 1)


def search(engine, initial, mode='covariance', evaluate=None):
    config = engine.config
    cache, scores, history = {}, {}, []
    weights = pressure_weights(engine)
    current = tuple(initial)

    def objective(taps):
        if taps not in cache:
            cache[taps] = engine.metrics(taps)[0] if evaluate is None else evaluate(taps)
        return cache[taps]

    value, stagnation = objective(current), 0
    for iteration in range(config['max_rounds']):
        candidates = neighbors(current, engine.data)
        if not candidates:
            break
        if mode == 'covariance':
            for taps in candidates:
                if taps not in scores:
                    scores[taps] = float(np.mean(weights*engine.moments(taps)[1]))
            candidates.sort(key=scores.__getitem__)
            n = min(config['shortlist_max'], config['shortlist_initial']*(1+stagnation))
            candidates = candidates[:n]
        best = min(candidates, key=objective)
        candidate_value = objective(best)
        accepted = (value-candidate_value)/(abs(value)+1e-12) >= config['relative_improvement']
        if accepted:
            current, value, stagnation = best, candidate_value, 0
        else:
            stagnation += 1
        history.append(dict(round=iteration+1, objective=value, accepted=accepted,
                            trial=best, evaluated_layouts=len(cache)))
        if stagnation >= config['max_stagnation']:
            break
    return current, dict(evaluated_layouts=len(cache), scored_layouts=len(scores),
                         design_cp=value, history=history)


class TabulatedObjective:
    def __init__(self, engine, nodes, losses):
        self.engine = engine
        self.start = nodes[0]
        self.step = nodes[1]-nodes[0]
        self.coefficients = CubicSpline(nodes, losses).c
        self.case = np.arange(len(engine.indices))[:, None]

    def __call__(self, layout):
        alpha = self.engine.posterior_alpha(layout)
        bins = np.clip(np.floor((alpha-self.start)/self.step).astype(int),0,self.coefficients.shape[1]-1)
        dx = alpha-(self.start+bins*self.step)
        c3,c2,c1,c0 = self.coefficients[:,bins,self.case]
        return float((((c3*dx+c2)*dx+c1)*dx+c0).mean())


class Study:
    def __init__(self, data_path=None, output=None):
        self.data_path = Path(data_path) if data_path else ROOT/'data'/'rae2822.npz'
        self.output = Path(output) if output else ROOT/'outputs'
        self.output.mkdir(parents=True, exist_ok=True)
        self.config = dict(DEFAULTS)
        self.data = load_data(self.data_path)
        self.model, self.error, self.residuals = train_model(self.data, self.config)
        self.design = Engine(self.data, self.model, self.error, self.config, design=True)
        self.test = Engine(self.data, self.model, self.error, self.config)
        self.prior = self.test.metrics(None)
        self.proposed = None
        self.search_stats = None

    def row(self, name, metrics, **extra):
        cp, aoa = metrics
        return dict(method=name, cp_rmse=cp, alpha_mae_deg=aoa,
                    joint_error=.5*(cp/self.prior[0]+aoa/self.prior[1]), **extra)

    def get_proposed(self):
        if self.proposed is None:
            self.proposed, self.search_stats = search(self.design, uniform_layout(self.data))
            write_json(self.output/'proposed_layout.json', dict(layout=self.proposed, **self.search_stats))
        return self.proposed

    def comparison(self, method):
        target = self.get_proposed()
        baseline = baseline_layout(self.data, method)
        layouts = baseline if method == 'random' else [baseline]
        values = [self.test.metrics(taps) for taps in layouts]
        rows = [self.row('Prior only', self.prior),
                self.row(NAMES[method], np.mean(values, 0)),
                self.row('Proposed', self.test.metrics(target))]
        folder = self.output/method
        write_csv(folder/'comparison.csv', rows)
        write_json(folder/'layouts.json', dict(baseline=layouts, proposed=target))
        common = []
        for k, taps in enumerate(layouts):
            ids = sorted(set(range(self.data['n_taps']))-set(taps)-set(target))
            base = self.test.metrics(taps, ids)[0]
            ours = self.test.metrics(target, ids)[0]
            common.append(dict(layout_number=k+1, common_taps=len(ids), baseline_cp_rmse=base,
                               proposed_cp_rmse=ours, reduction_percent=100*(base-ours)/base))
        write_csv(folder/'common_unobserved.csv', common)
        mean = np.mean([[r[k] for k in ('common_taps','baseline_cp_rmse','proposed_cp_rmse')] for r in common], 0)
        write_csv(folder/'common_unobserved_summary.csv', [dict(common_taps=mean[0],baseline_cp_rmse=mean[1],
                  proposed_cp_rmse=mean[2],reduction_percent=100*(mean[1]-mean[2])/mean[1])])
        a, cp = self.test.predict(target)
        base_cp = np.mean([self.test.predict(taps)[1] for taps in layouts], 0)
        np.savez_compressed(folder/'predictions.npz', test_indices=self.data['test'],
                            reference=self.test.truth, prior=self.test.prior_pressure,
                            proposed=cp.mean(1), baseline=base_cp.mean(1),
                            proposed_alpha=a.mean(1), alpha_true=self.test.alpha_true)
        plot_comparison(self, method, rows, layouts, target, base_cp.mean(1), cp.mean(1), folder)
        print(f'{NAMES[method]}: Cp={rows[1]["cp_rmse"]:.6f}, alpha={rows[1]["alpha_mae_deg"]:.6f}; '
              f'Proposed: Cp={rows[2]["cp_rmse"]:.6f}, alpha={rows[2]["alpha_mae_deg"]:.6f}', flush=True)
        return rows[1]

    def surrogate_experiment(self, tune=False):
        folder = self.output/'surrogate'
        if tune:
            scales = [(v,v,v) for v in (.3,.6,1.2,2.4)]
            scales += [(a,f,f) for a,f in ((.3,1.2),(.6,1.2),(.6,2.4),(1.2,.6),(1.2,2.4))]
            grid = []
            for scale in scales:
                for ridge in (.001,.01,.05,.2):
                    config = dict(self.config, length_scales=list(scale), ridge=ridge)
                    _, _, residual = train_model(self.data, config)
                    grid.append(dict(alpha_scale=scale[0],mach_scale=scale[1],reynolds_scale=scale[2],
                                     ridge=ridge,cv_pooled_rmse=float(np.sqrt(np.mean(residual**2)))))
            write_csv(folder/'training_cv_grid.csv', grid)
            write_json(folder/'selected_parameters.json', min(grid,key=lambda r:r['cv_pooled_rmse']))
        ids = self.data['test']
        pressure = self.model.predict(inputs(self.data, ids))
        error = pressure-self.data['cp_raw'][ids]
        write_csv(folder/'metrics.csv', [dict(cv_pooled_rmse=float(np.sqrt(np.mean(self.residuals**2))),
                  test_pooled_rmse=float(np.sqrt(np.mean(error**2))),
                  test_mean_case_rmse=float(np.sqrt(np.mean(error**2,1)).mean()))])
        np.savez_compressed(folder/'predictions.npz',test_indices=ids,reference=self.test.truth,prediction=pressure)
        plt = plotting()
        fig, axes = plt.subplots(2,1,figsize=(3.6,6.4),layout='constrained')
        for ax, indices, title in zip(axes,(np.arange(self.data['split_idx']),
                        np.arange(self.data['split_idx'],self.data['n_taps'])),('Upper surface','Lower surface')):
            x = self.test.truth[:,indices].ravel()
            y = pressure[:,indices].ravel()
            ax.hexbin(x,y,gridsize=65,mincnt=1,cmap='viridis',linewidths=0)
            limits = (min(x.min(),y.min()),max(x.max(),y.max()))
            ax.plot(limits,limits,'--',color='black',lw=.8)
            ax.set(title=title,xlabel='Measured $C_p$',ylabel='Predicted $C_p$')
        save_figure(fig,folder/'surrogate_prediction')

    def ablation_experiment(self):
        folder = self.output/'search_ablation'
        start = uniform_layout(self.data)
        nodes = np.linspace(*self.design.bounds,2*int(np.ceil(np.ptp(self.design.bounds)/.02))+1)
        losses = []
        for idx in self.data['opt']:
            pressure = self.model.predict(inputs(self.data,np.full(len(nodes),idx),nodes))
            losses.append(np.sqrt(np.mean((pressure-self.data['cp_raw'][idx])**2,1)))
        losses = np.asarray(losses).T
        fine = TabulatedObjective(self.design,nodes,losses)
        coarse = TabulatedObjective(self.design,nodes[::2],losses[::2])
        rows = []
        for mode in ('full','covariance'):
            taps, stats = search(self.design,start,mode,evaluate=fine)
            check, other = search(self.design,start,mode,evaluate=coarse)
            route = lambda s:[(r['accepted'],tuple(r['trial'])) for r in s['history']]
            if taps != check or route(stats) != route(other):
                raise RuntimeError('Search trajectory differs across interpolation resolutions.')
            inspected = {start,taps,*[tuple(r['trial']) for r in stats['history']]}
            error = max(abs(fine(t)-self.design.metrics(t)[0]) for t in inspected)
            if error >= 1e-7:
                raise RuntimeError('Interpolated objective failed exact verification.')
            rows.append(self.row(mode,self.test.metrics(taps),design_cp_rmse=self.design.metrics(taps)[0],
                                evaluated_layouts=stats['evaluated_layouts'],rounds=len(stats['history'])))
            write_json(folder/(mode+'_search.json'),dict(layout=taps,**stats))
            print(f'{mode}: {stats["evaluated_layouts"]} evaluated layouts',flush=True)
        write_csv(folder/'comparison.csv',rows)

    def sensitivity_experiment(self):
        taps = self.get_proposed()
        rows = []

        def record(group, level, engine, layout, bias=None):
            rows.append(dict(group=group,level=level,**self.row('Proposed',engine.metrics(layout,bias=bias))))

        for count in (8,12,16):
            layout = taps if count==12 else search(self.design,uniform_layout(self.data,count))[0]
            record('sensors',count,self.test,layout)
        for count in (20,50,100,200):
            record('ensemble_size',count,Engine(self.data,self.model,self.error,self.config,ensemble_size=count),taps)
        for std in (.20,.35,.50,.75,1.):
            record('ensemble_std',std,Engine(self.data,self.model,self.error,self.config,ensemble_std=std),taps)
        for std in (.02,.04,.06):
            record('noise_std',std,Engine(self.data,self.model,self.error,self.config,noise_std=std),taps)
        rows.append(dict(group='calibration_bias',level=0.,**self.row('Proposed',self.test.metrics(taps))))
        offsets = rng(4).normal(size=(12,len(taps)))
        for std in (.02,.04):
            results = [self.test.metrics(taps,bias=std*b) for b in offsets]
            rows.append(dict(group='calibration_bias',level=std,**self.row('Proposed',np.mean(results,0))))
        rows.append(dict(group='identified_dropout',level=0,**self.row('Proposed',self.test.metrics(taps))))
        for count in (1,2,3):
            step = 3 if count==3 else 4
            masks = {tuple(sorted((i+j*step)%12 for j in range(count))) for i in range(12)}
            results = [self.test.metrics(tuple(t for i,t in enumerate(taps) if i not in mask)) for mask in sorted(masks)]
            rows.append(dict(group='identified_dropout',level=count,**self.row('Proposed',np.mean(results,0))))
        write_csv(self.output/'sensitivity'/'metrics.csv',rows)
        plot_sensitivity(self,rows)


def plotting():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,
                         'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
    return plt


def save_figure(fig,path):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    for suffix in ('.pdf','.svg'):
        fig.savefig(path.with_suffix(suffix),bbox_inches='tight')
    plotting().close(fig)


def plot_comparison(study,method,rows,layouts,target,baseline_cp,proposed_cp,folder):
    plt = plotting()
    fig,axes = plt.subplots(1,3,figsize=(9,2.7),layout='constrained')
    for ax,key,title in zip(axes,('cp_rmse','alpha_mae_deg','joint_error'),
                           ('Pressure RMSE','Angle MAE (deg)','Joint error')):
        ax.bar(np.arange(3),[r[key] for r in rows],color=['#a8b0b5','#477da5','#d96332'],width=.6)
        ax.set_xticks(range(3),['Prior','Baseline','Proposed'])
        ax.set_title(title)
    save_figure(fig,folder/'comparison')
    d = study.data
    fig,axes = plt.subplots(4,2,figsize=(7.2,9.4),layout='constrained')
    targets = ((0.,.30),(0.,.75),(6.,.30),(6.,.75))
    available = set(range(len(d['test'])))
    picked = []
    for alpha,mach in targets:
        distance = ((study.test.alpha_true-alpha)/3.)**2+((d['M0'][d['test']]-mach)/.15)**2
        k = min(available,key=lambda i:distance[i])
        available.remove(k)
        picked.append(k)
    for pair,k in zip(axes,picked):
        for ax,side in zip(pair,(np.arange(d['split_idx']),np.arange(d['split_idx'],d['n_taps']))):
            side = side[np.argsort(d['tap_xsc'][side])]
            x = d['tap_xsc'][side]
            ax.plot(x,study.test.truth[k,side],'o',color='black',ms=2.5,label='Measured')
            ax.plot(x,study.test.prior_pressure[k,side],':',color='#9b9b9b',label='Prior')
            ax.plot(x,baseline_cp[k,side],'--',color='#477da5',label=NAMES[method])
            ax.plot(x,proposed_cp[k,side],color='#d96332',lw=1.4,label='Proposed')
            ax.invert_yaxis()
            ax.set(xlabel='$x/c$',ylabel='$C_p$',title=f'alpha={study.test.alpha_true[k]:.2f} deg, M={d["M0"][d["test"][k]]:.3f}')
    handles,labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=4,frameon=False)
    save_figure(fig,folder/'pressure_profiles')
    fig,ax = plt.subplots(figsize=(7.2,2.3),layout='constrained')
    x,z = d['tap_xsc'],d['tap_z']
    for offset,layout,label,color in ((.20,layouts[0],NAMES[method],'#477da5'),(0.,target,'Proposed','#d96332')):
        for side in (np.arange(d['split_idx']),np.arange(d['split_idx'],d['n_taps'])):
            side = side[np.argsort(x[side])]
            ax.plot(x[side],z[side]+offset,color='#b1b5b7',lw=.8)
        ax.scatter(x,z+offset,s=5,color='#b1b5b7')
        for ids,marker in (([i for i in layout if i<d['split_idx']],'o'),([i for i in layout if i>=d['split_idx']],'s')):
            ax.scatter(x[ids],z[ids]+offset,s=28,c=color,marker=marker,zorder=3)
        ax.text(1.02,offset,label,va='center')
    ax.set(xlabel='$x/c$',yticks=[],xlim=(-.03,1.38))
    ax.set_aspect('equal')
    save_figure(fig,folder/'layouts')


def plot_sensitivity(study,rows):
    plt = plotting()
    fig,axes = plt.subplots(2,3,figsize=(9,5),layout='constrained')
    groups = ('sensors','ensemble_size','ensemble_std','noise_std','calibration_bias','identified_dropout')
    base = study.row('Proposed',study.test.metrics(study.get_proposed()))
    for ax,group in zip(axes.flat,groups):
        selected = [r for r in rows if r['group']==group]
        for key,label,marker,color in zip(('cp_rmse','alpha_mae_deg','joint_error'),
                ('Pressure','Angle','Joint'),('o','s','^'),('#477da5','#d96332','#41895b')):
            ax.plot([r['level'] for r in selected],[100*(r[key]/base[key]-1) for r in selected],
                    marker=marker,color=color,label=label,ms=4)
        ax.axhline(0,color='#a0a0a0',lw=.6)
        ax.set(xlabel=group.replace('_',' '),ylabel='Error change (%)')
    handles,labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=3,frameon=False)
    save_figure(fig,study.output/'sensitivity'/'sensitivity')


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--data',type=Path,default=ROOT/'data'/'rae2822.npz')
    p.add_argument('--output',type=Path,default=ROOT/'outputs')
    return p


def comparison_main(method):
    args = parser('Compare a fixed sensor placement baseline with the proposed method.').parse_args()
    Study(args.data,args.output).comparison(method)
