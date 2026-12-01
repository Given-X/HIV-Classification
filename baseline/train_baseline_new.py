# -*- coding: utf-8 -*-
"""HIV TEM merged dataset baseline: train/test only, no augmentation.
Run: python train_baseline_new.py [--data-root PATH] [--check-only]
Never modifies input images. Test is evaluated only after the last epoch.
"""
import argparse
import csv
import hashlib
import json
import random
import re
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from PIL import Image

DATA_ROOT = Path(
    r"D:\BaiduNetdiskDownload\熊本大学 讲义资料\修士论文"
    r"\2026.1.9来自老师的图像数据"
    r"\merged_train_test_C_80px_20261130_142655_313355"
)
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-2
SEED = 42
CLASSES = ('immature', 'mature')
SOURCES = ('teacher', 'public')
EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
# Known overlapping train source images, as discussed. Do not delete files;
# stop if they are still present so that the dataset is not silently changed.
BLOCK_PUBLIC_TRAIN = {'0131001', '7825004', '6085007', '7824002'}
BLOCK_PUBLIC_BOTH = {'0133005', '0134005'}


def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def parse_source(path):
    stem = path.stem
    source, sep, name = stem.partition('__')
    if not sep or source not in SOURCES:
        raise ValueError(f'缺少 teacher__/public__ 来源前缀: {path}')
    if source == 'public':
        m = re.fullmatch(r'(\d+)_r\d+_x-?\d+_y-?\d+(?:_.*)?', name, re.I)
    else:
        m = re.fullmatch(r'(.+)_auto_\d+(?:_.*)?', name, re.I)
    if not m:
        raise ValueError(f'无法解析原图编号: {path}')
    return source, m.group(1).casefold(), name


def audit(root):
    records = []
    errors = []
    by_hash = defaultdict(list)
    by_group = defaultdict(set)
    for split in ('train', 'test'):
        folder = root / split
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        actual_dirs = {p.name for p in folder.iterdir() if p.is_dir()}
        if actual_dirs != set(CLASSES):
            raise ValueError(f'{folder}: 类别目录应仅为 {CLASSES}，实际 {actual_dirs}')
        for label in CLASSES:
            paths = sorted(p for p in (folder / label).rglob('*')
                           if p.is_file() and p.suffix.lower() in EXTENSIONS)
            if not paths:
                errors.append(f'空类别目录: {split}/{label}')
            for path in paths:
                source, group, name = parse_source(path)
                with Image.open(path) as img:
                    img = img.convert('RGB')
                    if img.size != (80, 80):
                        errors.append(f'不是80x80: {path} {img.size}')
                    digest = hashlib.sha256(str(img.size).encode() + img.tobytes()).hexdigest()
                rec = dict(split=split, label=label, source=source, source_id=group,
                           relative_path=path.relative_to(root).as_posix(), pixel_sha256=digest)
                records.append(rec)
                by_hash[digest].append(rec)
                by_group[(source, group)].add(split)
                if source == 'public' and (group in BLOCK_PUBLIC_BOTH or
                        (split == 'train' and group in BLOCK_PUBLIC_TRAIN)):
                    errors.append(f'已知重叠原图的样本仍在数据集: {rec["relative_path"]}')
                if source == 'teacher' and split == 'train' and group.endswith('dmso-098'):
                    # Only auto_0 was recommended for retention; do not silently skip others.
                    if not re.search(r'_auto_0$', name, re.I):
                        errors.append(f'DMSO-098 待排除样本仍在Train: {rec["relative_path"]}')
    for digest, rows in by_hash.items():
        if len({r['split'] for r in rows}) > 1 or len({r['label'] for r in rows}) > 1:
            errors.append('完全相同像素跨集合或类别: ' + ' | '.join(r['relative_path'] for r in rows))
        elif len(rows) > 1:
            errors.append('集合内完全重复: ' + ' | '.join(r['relative_path'] for r in rows))
    for (source, group), splits in by_group.items():
        if len(splits) > 1:
            errors.append(f'原图编号跨Train/Test: {source}/{group}')
    if errors:
        print('\n===== 检查未通过（未删除任何文件） =====')
        for err in errors[:50]:
            print(err)
        raise RuntimeError(f'共 {len(errors)} 个问题，请人工处理后重新运行。')
    counts = Counter((r['split'], r['source'], r['label']) for r in records)
    summary = []
    print('\n===== 实际数据数量 =====')
    for split in ('train', 'test'):
        for source in (*SOURCES, 'ALL'):
            values = [sum(counts[split, s, c] for s in SOURCES) if source == 'ALL'
                      else counts[split, source, c] for c in CLASSES]
            row = dict(split=split, source=source, immature=values[0], mature=values[1], total=sum(values))
            summary.append(row)
            print(f'{split}/{source}: immature={values[0]}, mature={values[1]}, total={sum(values)}')
    n_train = sum(r['split'] == 'train' for r in records)
    n_test = len(records) - n_train
    print(f'Train={n_train} ({n_train/len(records):.2%}), Test={n_test} ({n_test/len(records):.2%})')
    print('完全重复及解析后的原图编号检查通过。此检查不能代替原图配准。')
    unresolved = sorted({r['source_id'] for r in records if r['source']=='teacher' and r['source_id'] in {'img1362','img1420'}})
    if unresolved:
        print('WARNING: 此前程序D未解决的原图编号: ' + ', '.join(unresolved))
        print('可进行初步实验，但在正式报告结果前必须核实原图及重叠情况。')
    return records, summary, unresolved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DATA_ROOT)
    parser.add_argument('--check-only', action='store_true', help='仅检查数据，不训练')
    parser.add_argument('--seed', type=int, default=SEED)
    args = parser.parse_args()
    root = args.data_root.resolve()
    print(f'Dataset: {root}')
    records, summary, unresolved = audit(root)
    if args.check_only:
        print('只读数据检查结束。')
        return

    import numpy as np
    import torch
    from torch import nn, optim
    from torch.utils.data import DataLoader
    from torchvision import datasets, models, transforms
    from sklearn.metrics import (accuracy_score, f1_score, recall_score,
                                 balanced_accuracy_score, confusion_matrix, classification_report)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    train_ds = datasets.ImageFolder(str(root / 'train'), transform=transform)
    test_ds = datasets.ImageFolder(str(root / 'test'), transform=transform)
    expected_mapping = {'immature': 0, 'mature': 1}
    if train_ds.class_to_idx != expected_mapping or test_ds.class_to_idx != expected_mapping:
        raise RuntimeError('类别映射错误')
    # Ensure torchvision actually sees precisely the same files checked above.
    expected_paths = {r['relative_path'] for r in records}
    actual_paths = {Path(p).relative_to(root).as_posix() for ds in (train_ds,test_ds) for p,_ in ds.samples}
    if expected_paths != actual_paths:
        raise RuntimeError('审计文件列表与ImageFolder加载列表不一致，请检查额外文件或格式。')
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, generator=generator)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Same model and training parameters as train_classifier0(2).py.
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for param in model.parameters():
        param.requires_grad = False
    model.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(model.fc.in_features, 2))
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.fc.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    output = root / f'baseline_new_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    output.mkdir(exist_ok=False)
    write_csv(output/'dataset_snapshot.csv', records, list(records[0]))
    write_csv(output/'dataset_summary.csv', summary, list(summary[0]))
    config = dict(data_root=str(root), model='ResNet18', pretrained='ImageNet DEFAULT',
                  seed=args.seed, device=str(device), batch_size=BATCH_SIZE, epochs=EPOCHS,
                  lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, optimizer='AdamW',
                  loss='CrossEntropyLoss', augmentation=False, class_weights=False,
                  backbone_frozen=True, batchnorm_frozen=True, dropout=0.5,
                  class_to_idx=expected_mapping, unresolved_previous_audit=unresolved,
                  test_used_for_model_selection=False, torch_version=str(torch.__version__))
    write_json(output/'config.json', config)
    print(f'\nDevice: {device} | Seed: {args.seed} | Batch: {BATCH_SIZE} | Epochs: {EPOCHS}')
    print(f'每轮 {len(train_loader)} batches；仅训练FC，主干及BN冻结，无增强、无加权、无Val。')
    print(f'Output: {output}')
    history = []
    start = time.perf_counter()
    for epoch in range(1, EPOCHS+1):
        epoch_start = time.perf_counter()
        model.train()
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        total_loss, correct, n = 0.0, 0, 0
        for step, (inputs, labels) in enumerate(train_loader, 1):
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            n += labels.size(0)
            total_loss += loss.item()*labels.size(0)
            correct += (logits.argmax(1)==labels).sum().item()
            if step % 20 == 0 or step == len(train_loader):
                print(f'Epoch {epoch:02d}/{EPOCHS} | Batch {step}/{len(train_loader)}', flush=True)
        row = dict(epoch=epoch, train_loss=total_loss/n, train_accuracy=correct/n,
                   lr=optimizer.param_groups[0]['lr'], seconds=time.perf_counter()-epoch_start)
        history.append(row)
        write_csv(output/'training_history.csv', history, list(row))
        print(f'Epoch [{epoch:02d}/{EPOCHS}] | Train Loss: {row["train_loss"]:.4f} | '
              f'Train Acc: {row["train_accuracy"]:.2%} | {row["seconds"]:.1f}s', flush=True)

    # No test access for selecting an epoch, LR, or hyperparameters.
    torch.save(model.state_dict(), output/'final_baseline.pth')
    print('\n===== 第30轮完成，开始最终Test =====')
    model.eval()
    predictions = []
    cursor = 0
    with torch.inference_mode():
        for inputs, labels in test_loader:
            logits = model(inputs.to(device))
            probs = logits.softmax(1).cpu().numpy()
            pred = probs.argmax(1)
            losses = nn.functional.cross_entropy(logits, labels.to(device), reduction='none').cpu().numpy()
            for i, true in enumerate(labels.tolist()):
                path, actual = test_ds.samples[cursor]
                assert true == actual
                source, group, _ = parse_source(Path(path))
                predictions.append(dict(relative_path=Path(path).relative_to(root).as_posix(),
                    source=source, source_id=group, true_label=CLASSES[true], predicted_label=CLASSES[int(pred[i])],
                    p_immature=float(probs[i,0]), p_mature=float(probs[i,1]), correct=int(true==pred[i]),
                    loss=float(losses[i])))
                cursor += 1
    assert cursor == len(test_ds)
    write_csv(output/'test_predictions.csv', predictions, list(predictions[0]))
    metrics = {}
    table = []
    for source in ('ALL', 'teacher', 'public'):
        rows = [r for r in predictions if source=='ALL' or r['source']==source]
        if not rows:
            print(f'{source}: no test samples'); continue
        y = [expected_mapping[r['true_label']] for r in rows]
        p = [expected_mapping[r['predicted_label']] for r in rows]
        matrix = confusion_matrix(y, p, labels=[0,1])
        support = Counter(y)
        recalls = recall_score(y,p,labels=[0,1],average=None,zero_division=0)
        both_present = all(support[c] for c in [0,1])
        item = dict(source=source, n=len(y), immature=support[0], mature=support[1],
                    accuracy=float(accuracy_score(y,p)), macro_f1=float(f1_score(y,p,labels=[0,1],average='macro',zero_division=0)),
                    balanced_accuracy=float(balanced_accuracy_score(y,p)) if both_present else None,
                    immature_recall=float(recalls[0]) if support[0] else None,
                    mature_recall=float(recalls[1]) if support[1] else None,
                    majority_baseline=max(support.values())/len(y), loss=sum(r['loss'] for r in rows)/len(y))
        table.append(item)
        metrics[source] = dict(**item, confusion_matrix=matrix.tolist(),
            classification_report=classification_report(y,p,labels=[0,1],target_names=list(CLASSES),output_dict=True,zero_division=0))
        print(f'\n===== Test: {source} (n={len(y)}) =====')
        for k in ('accuracy','macro_f1','balanced_accuracy','immature_recall','mature_recall','majority_baseline'):
            print(f'{k}: {item[k]:.2%}' if item[k] is not None else f'{k}: N/A')
        print('Confusion Matrix (rows=true, cols=pred; immature, mature):\n', matrix)
        write_csv(output/f'confusion_matrix_{source}.csv', [
            dict(true_label=CLASSES[i], immature=int(matrix[i,0]), mature=int(matrix[i,1])) for i in range(2)],
            ['true_label','immature','mature'])
    write_json(output/'test_metrics.json', metrics)
    write_csv(output/'test_metrics_summary.csv', table, list(table[0]))
    print(f'\nFinished. Total seconds: {time.perf_counter()-start:.1f}\nOutput: {output}')
    if unresolved:
        print('WARNING: preliminary results only until unresolved raw-source audit is completed.')


if __name__ == '__main__':
    main()
