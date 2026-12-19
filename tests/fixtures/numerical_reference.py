"""Numerical regression reference functions used only by the tests."""


def epidemic_transition(x: np.ndarray, q: np.ndarray, model, rng: np.random.Generator, severity65_multiplier: float, contacts: np.ndarray, return_flows: bool=False):
    infectious = x[..., I1] + model.xi * x[..., I2]
    pressure = infectious / model.population @ np.asarray(contacts, float).T
    p_inf = -np.expm1(-(q * getattr(model, 'transmission_scale', 1.0) * pressure))
    p_inf = np.clip(p_inf, 0.0, 1.0)
    a = rng.binomial(x[..., S], p_inf)
    b = rng.binomial(x[..., E1], model.pE)
    c = rng.binomial(x[..., E2], model.pE)
    d = rng.binomial(x[..., I1], model.pI)
    exit_i = rng.binomial(x[..., I2], model.pI)
    ph = np.broadcast_to(model.p_hospital, x.shape[:-1]).copy()
    ph[..., 2] = np.clip(ph[..., 2] * severity65_multiplier, 1e-12, 1.0)
    ih = rng.binomial(exit_i, ph)
    ir = exit_i - ih
    exit_h = rng.binomial(x[..., H], model.p_exit_hospital)
    hu = rng.binomial(exit_h, model.p_icu)
    hr = exit_h - hu
    ur = rng.binomial(x[..., U], model.p_exit_icu)
    out = x.copy()
    out[..., S] -= a
    out[..., E1] += a - b
    out[..., E2] += b - c
    out[..., I1] += c - d
    out[..., I2] += d - ih - ir
    out[..., H] += ih - hu - hr
    out[..., U] += hu - ur
    out[..., R] += ir + hr + ur
    if return_flows:
        return (out, a, ih, {'I2_R': ir, 'H_R': hr, 'U_R': ur, 'H_U': hu})
    return (out, a, ih)


def fit_england_member(mi):
    c = _CONTEXT
    X, XN = (c['X'], c['XN'])
    A, D, R, next_mask = (c['A'], c['D'], c['R'], c['next_mask'])
    cfg, seed, n_actions = (c['config'], c['seed'], c['n_actions'])
    dev = torch.device('cpu')
    torch.set_num_threads(1)
    print(f'FIT member {mi + 1}/{c['members']} START pid={os.getpid()}', flush=True)
    begin = time.perf_counter()
    tensor_XN = torch.from_numpy(XN).to(dev)
    masks = torch.from_numpy(next_mask).to(dev)
    valid = np.arange(len(A))
    torch.manual_seed(int(seed) + 1009 * mi)
    online = planner.QNetwork(X.shape[1], n_actions).to(dev)
    target = planner.QNetwork(X.shape[1], n_actions).to(dev)
    target.load_state_dict(online.state_dict())
    rng = np.random.default_rng(seed + mi * 7919)
    boot = rng.choice(valid, size=len(valid), replace=True)
    logs = []
    iters = int(cfg['fqi_iterations'])
    for it in range(1, iters + 1):
        online.eval()
        target.eval()
        with torch.no_grad():
            qnext = []
            for start in range(0, len(A), 32768):
                x = tensor_XN[start:start + 32768]
                qo = online(x)
                mt = masks[start:start + 32768]
                choice = qo.masked_fill(~mt, -1000000000000.0).argmax(dim=1)
                qt = target(x).gather(1, choice[:, None]).squeeze(1)
                qnext.append(qt.cpu().numpy())
            qnext = np.concatenate(qnext)
        Y = (R + (1 - D) * qnext).astype(np.float32)
        torch_gen = torch.Generator()
        torch_gen.manual_seed(seed + mi * 100003 + it)
        loader = DataLoader(TensorDataset(torch.from_numpy(X[boot]), torch.from_numpy(A[boot]), torch.from_numpy(Y[boot])), batch_size=int(cfg['batch_size']), shuffle=True, generator=torch_gen)
        optimizer = torch.optim.AdamW(online.parameters(), lr=float(cfg['learning_rate']), weight_decay=float(cfg['weight_decay']))
        online.train()
        for _ in range(int(cfg['epochs_per_iteration'])):
            for xb, ab, yb in loader:
                xb = xb.to(dev)
                ab = ab.to(dev)
                yb = yb.to(dev)
                pred = online(xb).gather(1, ab.long()[:, None]).squeeze(1)
                loss = torch.nn.functional.smooth_l1_loss(pred, yb)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(online.parameters(), float(cfg['grad_clip_norm']))
                optimizer.step()
        if it % int(cfg['target_sync_every']) == 0:
            target.load_state_dict(copy.deepcopy(online.state_dict()))
        with torch.no_grad():
            idx = rng.choice(len(A), size=min(len(A), 10000), replace=False)
            xt = torch.from_numpy(X[idx]).to(dev)
            err = online(xt).gather(1, torch.from_numpy(A[idx]).long().to(dev)[:, None]).squeeze(1).cpu().numpy() - Y[idx]
            logs.append({'member': mi, 'iteration': it, 'held_training_subset_rmse': float(np.sqrt(np.mean(err * err)))})
        if it == 1 or it % 6 == 0 or it == iters:
            print(f'FIT member {mi + 1}/{c['members']} FQI {it}/{iters} elapsed={time.perf_counter() - begin:.1f}s', flush=True)
    state = {k: v.cpu().detach().clone() for k, v in online.state_dict().items()}
    if c['checkpoint_dir'] is not None:
        _save_member(c['checkpoint_dir'], mi, c['digest'], state, logs)
    print(f'FIT member {mi + 1}/{c['members']} FINISHED elapsed={time.perf_counter() - begin:.1f}s', flush=True)
    return (mi, state, logs)


def fit_belgium_member(mi):
    c = _FIT_CTX
    X = c['X']
    XN = c['XN']
    A = c['A']
    D = c['D']
    R = c['R']
    masks = c['masks']
    config = c['config']
    seed = int(c['seed'])
    mi = int(mi)
    torch.set_num_threads(1)
    begin = time.monotonic()
    print(f'BE PARALLEL FIT member {mi + 1}/{c['members']} START pid={os.getpid()}', flush=True)
    online_next = torch.from_numpy(XN)
    tensor_mask = torch.from_numpy(masks)
    valid = np.arange(len(A))
    torch.manual_seed(seed + 1009 * mi)
    online = QNetwork()
    target = QNetwork()
    target.load_state_dict(online.state_dict())
    rng = np.random.default_rng(seed + mi * 7919)
    boot = rng.choice(valid, size=len(A), replace=True)
    logs = []
    for k in range(1, int(config['fqi_iterations']) + 1):
        online.eval()
        target.eval()
        est = []
        with torch.no_grad():
            for lo in range(0, len(A), 32768):
                x = online_next[lo:lo + 32768]
                mask = tensor_mask[lo:lo + 32768]
                idx = online(x).masked_fill(~mask, -1000000000000.0).argmax(1)
                est.append(target(x).gather(1, idx[:, None]).squeeze(1).numpy())
        Y = (R + (1 - D) * np.concatenate(est)).astype(np.float32)
        gen = torch.Generator()
        gen.manual_seed(seed + mi * 100003 + k)
        loader = DataLoader(TensorDataset(torch.from_numpy(X[boot]), torch.from_numpy(A[boot]), torch.from_numpy(Y[boot])), batch_size=int(config['batch_size']), shuffle=True, generator=gen)
        optim = torch.optim.AdamW(online.parameters(), lr=float(config['learning_rate']), weight_decay=float(config['weight_decay']))
        online.train()
        for _ in range(int(config['epochs_per_iteration'])):
            for xb, ab, yb in loader:
                pred = online(xb).gather(1, ab[:, None]).squeeze(1)
                loss = torch.nn.functional.smooth_l1_loss(pred, yb)
                optim.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(online.parameters(), float(config['grad_clip_norm']))
                optim.step()
        if k % int(config['target_sync_every']) == 0:
            target.load_state_dict(copy.deepcopy(online.state_dict()))
        logs.append(dict(member=mi, iteration=k))
        if k == 1 or k % 6 == 0 or k == int(config['fqi_iterations']):
            print(f'BE PARALLEL FIT member {mi + 1}/{c['members']} FQI {k}/{config['fqi_iterations']} elapsed={time.monotonic() - begin:.1f}s', flush=True)
    state = {key: v.detach().cpu().clone() for key, v in online.state_dict().items()}
    if c['checkpoint_dir'] is not None:
        _save_member(c['checkpoint_dir'], mi, c['digest'], state, logs)
        payload = None
    else:
        payload = {key: v.numpy().copy() for key, v in state.items()}
    print(f'BE PARALLEL FIT member {mi + 1}/{c['members']} FINISHED elapsed={time.monotonic() - begin:.1f}s', flush=True)
    return (mi, payload, logs)
