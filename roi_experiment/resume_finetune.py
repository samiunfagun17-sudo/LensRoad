"""Default: verify only. --run continues both ROI runs from committed epochs."""
import argparse
import contextlib
import datetime
import faulthandler
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import traceback
import zipfile

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight

import compare_finetuned
import finetune as ft
from data import HERE, dataset
from model import CLASS_NAMES

ROOT = HERE / 'resumed_roi_v1'
OLD = ft.ROOT / 'paired_roi'
NAMES = ('paired_roi', 'all_roi')
LIMIT = 30


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def initial(name):
    if name == 'all_roi':
        return ft.SOURCE / name / 'best.keras', []
    history = pd.read_csv(OLD / 'training_log.csv')
    monitor = [json.loads(s) for s in (OLD / 'validation_monitor.jsonl').read_text().splitlines()]
    if (history.epoch.tolist() != list(range(4)) or
            [m['epoch'] for m in monitor] != [1, 2, 3, 4] or
            not np.all(np.diff(history.val_loss) < 0)):
        raise RuntimeError('Expected four strictly improving paired epochs. Recheck legacy state.')
    return OLD / 'best.keras', [dict(row, **m) for row, m in zip(history.to_dict('records'), monitor)]


def latest(folder):
    paths = sorted(folder.glob('epoch_[0-9][0-9]'))
    return paths[-1] if paths else None


def configure(path):
    net = keras.models.load_model(path, compile=False)
    base = net.get_layer('densenet121')
    base.trainable = True
    for layer in base.layers:
        layer.trainable = (layer.name.startswith('conv5_block') and
                           not isinstance(layer, keras.layers.BatchNormalization))
    back = list(base.trainable_variables)
    head = list(net.layers[-1].trainable_variables)
    if (len(back) != 32 or len(head) != 2 or
            set(map(id, net.trainable_variables)) != set(map(id, back + head))):
        raise ValueError('Unexpected DenseNet121 final block or classifier')
    trainer = ft.Trainer(net, back, head)
    trainer.compile(run_eagerly=False)
    trainer.opt_back.build(back)
    trainer.opt_head.build(head)
    return trainer


def variables(model):
    # Includes AdamW iterations, rates, moments and the dropout seed generator.
    return list(model.opt_back.variables) + list(model.opt_head.variables) + [
        v for v in model.net.non_trainable_variables if 'seed_generator' in v.path]


def save_epoch(folder, model, state):
    dest = folder / f"epoch_{state['epoch']:02d}"
    if dest.exists():
        raise FileExistsError(dest)
    tmp = Path(tempfile.mkdtemp(prefix='.pending-', dir=folder))
    model.net.save(tmp / 'model.keras')
    np.savez(tmp / 'optimizers.npz', *(v.numpy() for v in variables(model)))
    record = dict(state, checksums={p.name: digest(p) for p in tmp.iterdir()})
    (tmp / 'state.json').write_text(json.dumps(record, indent=2, allow_nan=False))
    tmp.rename(dest)  # Only complete, committed directories participate in resume.
    return dest


def restore(folder):
    state = json.loads((folder / 'state.json').read_text())
    for file, expected in state.pop('checksums').items():
        if digest(folder / file) != expected:
            raise ValueError(f'Checkpoint checksum mismatch: {file}')
    model = configure(folder / 'model.keras')
    with np.load(folder / 'optimizers.npz', allow_pickle=False) as saved:
        for v, key in zip(variables(model), saved.files, strict=True):
            v.assign(saved[key])
    return model, state


def advance(state, row):
    state['history'].append(row)
    state['epoch'] = row['epoch']
    if row['val_loss'] < state['best_loss']:
        state.update(best_loss=row['val_loss'], best_epoch=row['epoch'], wait=0, plateau=0)
    else:
        state['wait'] += 1
        state['plateau'] += 1
        if state['plateau'] == 2:
            state['plateau'] = 0
            return True
    return False


def prepare(name):
    keras.backend.clear_session()
    keras.utils.set_random_seed(42)
    source, history = initial(name)
    frame = ft.results.inputs(name)
    train, val = (frame[frame.split == s] for s in ('train', 'val'))
    if (frame.groupby('scene_id').split.nunique().max() != 1 or
            not (frame.class_id.map(dict(enumerate(CLASS_NAMES))) == frame.label).all()):
        raise ValueError('Split or class mapping mismatch')
    weights = compute_class_weight('balanced', classes=np.arange(5), y=train.class_id)
    audit = json.loads((HERE / 'quality_v1' / 'report.json').read_text())
    expected = audit['object_class_weights' if name == 'all_roi' else 'paired_class_weights']
    if audit['issues_count'] or not np.allclose(weights, [expected[c] for c in CLASS_NAMES], atol=1e-6):
        raise ValueError('Unexpected audit or class weights')
    identity = [digest(source), hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()]
    last = latest(ROOT / name)
    if last:
        model, state = restore(last)
        if state['identity'] != identity or state['name'] != name:
            raise ValueError('Source or manifest changed')
    else:
        model = configure(source)
        state = dict(name=name, identity=identity, epoch=0, history=[], best_loss=1e30,
                     best_epoch=0, wait=0, plateau=0, resumed_seconds=0.)
        for row in history:
            advance(state, row)
        if history:
            print('Epoch 4 weights; AdamW moments/iterations unavailable, starting fresh. '
                  'Both rates unchanged and both wait counters zero from validation history.')
    print(name, 'completed:', state['epoch'], 'best:', state['best_epoch'],
          'rates:', float(model.opt_back.learning_rate.numpy()), float(model.opt_head.learning_rate.numpy()),
          'wait:', state['wait'], 'plateau:', state['plateau'], flush=True)
    return model, state, train, val, dict(enumerate(map(float, weights)))


def verify(name):
    model, state, train, val, weights = prepare(name)
    x, y = next(iter(dataset(train.head(2), 'roi')))
    with tf.GradientTape() as tape:
        probs = model.net(x, training=False)
        loss = tf.reduce_mean(keras.losses.sparse_categorical_crossentropy(y, probs))
    grads = tape.gradient(loss, model.back + model.head)
    if any(g is None or not np.isfinite(g.numpy()).all() or not np.any(g.numpy()) for g in grads):
        raise ValueError('Invalid gradient')
    # Exercise nonzero optimizer-state serialization on disposable variables only.
    model.opt_back.iterations.assign(17)
    model.opt_head.iterations.assign(17)
    model.opt_back.variables[2].assign(tf.ones_like(model.opt_back.variables[2]))
    with tempfile.TemporaryDirectory() as tmp:
        restored, record = restore(save_epoch(Path(tmp), model, state))
        if record != state:
            raise ValueError('State round trip failed')
        for a, b in zip(variables(model), variables(restored), strict=True):
            np.testing.assert_array_equal(a.numpy(), b.numpy())
        np.testing.assert_allclose(probs.numpy(), restored.net(x, training=False).numpy(), atol=1e-6)
    print(name, 'PASS: gradients, model and optimizer round trip;', len(train), len(val),
          'train/val; next epoch', state['epoch'] + 1, flush=True)


def train_one(name):
    folder = ROOT / name
    folder.mkdir(exist_ok=True)
    model, state, train, val, weights = prepare(name)
    validation = dataset(val, 'roi')
    while state['epoch'] < LIMIT and state['wait'] < 5:
        epoch = state['epoch'] + 1
        start = time.monotonic()
        # Explicit epoch-indexed shuffle makes the order repeatable after a restart.
        ordered = train.sample(frac=1, random_state=42 + epoch)
        history = model.fit(dataset(ordered, 'roi'), validation_data=validation,
                            initial_epoch=epoch-1, epochs=epoch, shuffle=False,
                            class_weight=weights, verbose=2)
        row = {k: float(v[-1]) for k, v in history.history.items()}
        if not np.isfinite(list(row.values())).all():
            raise ValueError('Nonfinite metrics; previous committed checkpoint preserved')
        pred = model.net.predict(validation, verbose=0).argmax(axis=1)
        y = val.class_id.to_numpy()
        cm = confusion_matrix(y, pred, labels=np.arange(5))
        row.update(epoch=epoch, macro_f1=float(f1_score(y, pred, average='macro', zero_division=0)),
                   manhole_fp=int(cm[:, 2].sum()-cm[2, 2]),
                   backbone_lr=float(model.opt_back.learning_rate.numpy()),
                   classifier_lr=float(model.opt_head.learning_rate.numpy()))
        row.update({'recall_'+c: float(r) for c, r in zip(CLASS_NAMES, cm.diagonal()/cm.sum(1))})
        if advance(state, row):
            for opt in (model.opt_back, model.opt_head):
                opt.learning_rate.assign(opt.learning_rate * .5)
        state['resumed_seconds'] += time.monotonic() - start
        saved = save_epoch(folder, model, state)
        print(datetime.datetime.now().isoformat(), saved, row, 'best epoch', state['best_epoch'],
              'early-stop wait', state['wait'], flush=True)
    return state


def finish(states):
    # Stage all reports together. The old comparison script expects its original
    # relative layout, so bind its module-local HERE to an isolated report tree.
    stage = Path(tempfile.mkdtemp(prefix='.reports-', dir=ROOT))
    reports = stage / 'fine_tuning_v1'
    reports.mkdir()
    ft.results.ROOT = reports
    for name, state in states.items():
        dest = reports / name
        dest.mkdir()
        best = state['best_epoch']
        checkpoint = OLD/'best.keras' if name == 'paired_roi' and best == 4 else (
            ROOT / name / f'epoch_{best:02d}' / 'model.keras')
        shutil.copyfile(checkpoint, dest / 'best.keras')
        history = pd.DataFrame(state['history'])
        history.to_csv(dest / 'training_log.csv', index=False)
        (dest / 'training_summary.json').write_text(json.dumps(state, indent=2))
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for ax, key in zip(axes, ('accuracy', 'loss')):
            for prefix in ('', 'val_'):
                ax.plot(history.epoch, history[prefix+key], label=prefix+key)
            ax.axvline(best, color='gray', linestyle=':')
            ax.set(xlabel='Epoch', title=key)
            ax.legend()
        fig.tight_layout()
        fig.savefig(dest/'training_curves.png', dpi=180)
        plt.close(fig)
        ft.results.evaluate(name, 'val')
        frozen = stage / ft.SOURCE.name / name
        frozen.mkdir(parents=True)
        shutil.copyfile(ft.SOURCE/name/'test_metrics.json', frozen/'test_metrics.json')
    for name in NAMES:
        ft.results.evaluate(name, 'test')
    compare_finetuned.HERE = stage
    compare_finetuned.main()
    reports.rename(ROOT / 'final')
    print('Final comparison:', ROOT/'final'/'comparison_with_frozen.csv')
    print(pd.read_csv(ROOT/'final'/'comparison_with_frozen.csv').to_string(index=False))


def run():
    import msvcrt
    ROOT.mkdir(exist_ok=True)
    with (ROOT/'run.lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        if (ROOT/'final').exists():
            print('Already complete:', ROOT/'final')
            return
        with (ROOT/'diagnostics.log').open('a', buffering=1) as log:
            faulthandler.enable(file=log)
            try:
                print(datetime.datetime.now(), 'PID', os.getpid(), file=log)
                states = {}
                for name in NAMES:
                    states[name] = train_one(name)
                    gc.collect()
                    print(datetime.datetime.now(), name, 'completed', states[name]['epoch'], file=log)
                finish(states)
            except BaseException:
                traceback.print_exc(file=log)
                raise
            finally:
                faulthandler.disable()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run', action='store_true')
    mode.add_argument('--check', action='store_true')
    if parser.parse_args().run:
        run()
    else:
        for experiment in NAMES:
            verify(experiment)
        print('Checks complete. No training or test evaluation performed.')
