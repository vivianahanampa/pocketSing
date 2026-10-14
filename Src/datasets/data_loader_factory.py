import json
import torch
from torchvision import transforms
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from .dataset import SignertDataset
from .length_bucket_sampler import LengthBucketBatchSampler
from Src.datasets.augmentations.gaussian_noise import GaussianNoise

PAD_IDX = 0
MAX_SEQ_TRAINING = 300


class DataFactory:
    def __init__(self, args, device=None, generator=None, show_ratios=False):
        self.args = args
        self.device = device
        self.generator = generator
        self.show_ratios = show_ratios

        self.transform = transforms.Compose(
            [GaussianNoise(args.gaussian_mean, args.gaussian_std)]
        )

        self.train_set = None
        self.val_set = None
        self.eval_set = None

    def _pad_keypoints_gcn(self, keypoints):
        fixed_len = 50
        batch_size = len(keypoints)
        device = keypoints[0].device
        dtype = keypoints[0].dtype
        padded = torch.full(
            (batch_size, fixed_len, 96, 2), PAD_IDX, device=device, dtype=dtype
        )

        for i, seq in enumerate(keypoints):
            L = seq.size(0)
            if L >= fixed_len:
                start = torch.randint(0, L - fixed_len + 1, (1,), device=device).item()
                padded[i] = seq[start: start + fixed_len]
            else:
                padded[i, :L] = seq
        return padded

    def _prepare_keypoints_tensor(self, keypoints):
        if self.args.model_name in ["pose_tgcn", "gcn_bert"]:
            keypoints = self._pad_keypoints_gcn(keypoints)
        else:
            keypoints = pad_sequence(keypoints, batch_first=True, padding_value=PAD_IDX)

        keypoints = keypoints.flatten(start_dim=2).float()

        if keypoints.shape[1] > MAX_SEQ_TRAINING:
            keypoints = keypoints[:, :MAX_SEQ_TRAINING, :]

        padding_mask = (keypoints == PAD_IDX).all(dim=2)

        # A clip whose every frame is all-zeros (failed pose detection) ends up
        # flagged as entirely padding. src_key_padding_mask then masks every key,
        # attention softmaxes over a row of -inf, and the resulting NaN spreads
        # through the batch mean -- which silently kills training for the
        # mean-pooling encoder variants. Keep the first position valid so such a
        # sample stays finite. This is a no-op for any batch that has no
        # fully-masked row (WLASL, MSASL, ASL-Citizen and LSA64 have none); the
        # CLS variants were already immune because they prepend a valid token.
        fully_masked = padding_mask.all(dim=1)
        if fully_masked.any():
            padding_mask[fully_masked, 0] = False

        return keypoints, padding_mask

    def collate_fn(self, batch):
        keypoints_batch, labels, video_names, video_indices = zip(*batch)
        keypoints_batch, padding_mask = self._prepare_keypoints_tensor(keypoints_batch)
        labels_tensor = torch.tensor(labels, dtype=torch.long).to(
            keypoints_batch.device
        )
        return (
            keypoints_batch,
            padding_mask,
            labels_tensor,
            video_names,
            list(video_indices),
        )

    def load_train(self):
        args = self.args
        transform_train = self.transform if args.train_augmentation else None

        self.train_set = SignertDataset(
            args.training_set_path,
            transform=transform_train,
            args=args,
            device=self.device,
        )

        common = dict(
            num_workers=args.num_workers,
            collate_fn=self.collate_fn,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2,
        )

        if getattr(args, "bucket_by_length", 0):
            # Group similar lengths so a batch is not stretched to its longest
            # clip. Affects speed and batch composition only; correctness of the
            # gate and the readout comes from masked_mean().
            train_loader = DataLoader(
                self.train_set,
                batch_sampler=LengthBucketBatchSampler(
                    self.train_set.clip_lengths(),
                    batch_size=args.batch_size,
                    pool_batches=getattr(args, "bucket_pool_batches", 50),
                    generator=self.generator,
                ),
                **common,
            )
        else:
            train_loader = DataLoader(
                self.train_set,
                shuffle=True,
                generator=self.generator,
                batch_size=args.batch_size,
                **common,
            )

        return self.train_set, train_loader

    def load_val(self):
        args = self.args
        if not args.validation_set_path:
            return None, None

        transform_val = self.transform if args.val_augmentation else None

        self.val_set = SignertDataset(
            args.validation_set_path,
            transform=transform_val,
            dict_labels_dataset=self.train_set.dict_labels_dataset,
            inv_dict_labels_dataset=self.train_set.inv_dict_labels_dataset,
            args=args,
            device=self.device,
        )

        val_loader = DataLoader(
            self.val_set,
            shuffle=False,
            generator=self.generator,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            collate_fn=self.collate_fn,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2,
        )

        return self.val_set, val_loader

    def load_test(self, train_set=None):
        if train_set is not None:
            self.train_set = train_set
        args = self.args
        if not args.testing_set_path:
            return None, None

        transform_test = self.transform if args.test_augmentation else None

        self.eval_set = SignertDataset(
            args.testing_set_path,
            transform=transform_test,
            dict_labels_dataset=self.train_set.dict_labels_dataset,
            inv_dict_labels_dataset=self.train_set.inv_dict_labels_dataset,
            args=args,
            device=self.device,
        )

        eval_loader = DataLoader(
            self.eval_set,
            shuffle=False,
            generator=self.generator,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            collate_fn=self.collate_fn,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2,
        )

        return self.eval_set, eval_loader

    def compute_class_weights(self):
        args = self.args
        if args.loss_weighted_factor == 0:
            return None

        dataset = self.val_set if self.val_set else self.train_set
        class_weights = [
            dataset.ratios[i] ** args.loss_weighted_factor
            for i in range(args.num_classes)
        ]
        total = sum(class_weights)
        class_weights = [w / total for w in class_weights]
        if self.show_ratios:
            name_ratios = {
                dataset.inv_dict_labels_dataset[i]: w
                for i, w in enumerate(class_weights)
            }
            print("name_ratios:")
            print(json.dumps(name_ratios, indent=4))
            print("\\\\\\" * 20)
            print("class_weight:", class_weights)

        return class_weights

    def load_all(self):
        train_set, train_loader = self.load_train()
        val_set, val_loader = self.load_val()
        eval_set, eval_loader = self.load_test()
        class_weights = self.compute_class_weights()
        return (
            train_set,
            train_loader,
            val_set,
            val_loader,
            eval_set,
            eval_loader,
            class_weights,
        )
