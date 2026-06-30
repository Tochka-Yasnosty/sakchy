from argparse import ArgumentParser

import lightly.loss
import lightning.pytorch as pl
import torch
import torchvision.utils as vutils
from algo.lightning_compat import linear_warmup_decay, make_optimizer
from algo.utils import exclude_from_wt_decay, norm, process_batch_for_nnclr, gather
from models.contrastive import NNCLR
from pyutils.parser import str2bool
import torch.nn.functional as F
from typing import Tuple


class NNCLR_ContextAware(pl.LightningModule):
    def __init__(self, model, hparams, scheduler=True, temperature=0.5, weight_decay=1e-6, learning_rate=1e-4,
                 z_dim=512, queue_size=10,
                 warmup_epochs=5, optim='adam', mlp_norm=False, context_aware=False, *args, **kwargs):
        super(NNCLR_ContextAware, self).__init__()
        self.z_dim = z_dim
        self.model = NNCLR(model, z_dim, 512, batch_norm=mlp_norm)

        self.optim = optim
        self.learning_rate = learning_rate
        self.temperature = temperature
        self.weight_decay = weight_decay

        self.queue_size = queue_size
        self.context_aware = context_aware

        self.scheduler = scheduler
        self.warmup_epochs = warmup_epochs
        self.save_hyperparameters(hparams)
        self.show_input_every = 1000
        self.show_n = 64
        print(self.model)

        self.register_buffer("queue", torch.randn(self.queue_size, 512))
        self.register_buffer("queue_loc", -torch.ones(self.queue_size, dtype=torch.long))
        self.register_buffer("queue_pat", -torch.ones(self.queue_size, dtype=torch.long))
        self.register_buffer("queue_num", -torch.ones(self.queue_size, dtype=torch.long))
        self.queue = F.normalize(self.queue, dim=1)
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

        self.criterion = lightly.loss.NTXentLoss(temperature=self.temperature)

    @torch.no_grad()
    def dequeue_and_enqueue(self, z: torch.Tensor, loc: torch.Tensor, pat_name: torch.Tensor) -> None:
        """Adds new samples and removes old samples from the queue in a FIFO manner.

        Args:
            z: Batch of projected features of shape (B, D).
            loc: Anatomical region indices of shape (B,).
            pat_name: Patient ID indices of shape (B,).
        """
        z = gather(z)
        loc = gather(loc)
        pat_name = gather(pat_name)

        batch_size = self.hparams.batch_size

        ptr = int(self.queue_ptr)  # type: ignore
        assert self.queue_size % batch_size == 0

        self.queue[ptr: ptr + batch_size, :] = z
        self.queue_loc[ptr: ptr + batch_size] = torch.squeeze(loc)  # type: ignore
        self.queue_pat[ptr: ptr + batch_size] = torch.squeeze(pat_name)  # type: ignore

        ptr = (ptr + batch_size) % self.queue_size

        self.queue_ptr[0] = ptr  # type: ignore

    @torch.no_grad()
    def find_nn(self, z: torch.Tensor, loc: torch.Tensor, pat_name: torch.Tensor, context_aware: bool) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Finds the nearest neighbour of each sample in the queue.

        When context_aware=True, restricts the search to samples with the same
        patient ID and anatomical location before falling back to global argmax.

        Args:
            z: Batch of projected features of shape (B, D).
            loc: Anatomical region index for each sample, shape (B,).
            pat_name: Patient ID index for each sample, shape (B,).
            context_aware: If True, constrain nearest-neighbour lookup to
                same-patient-and-location queue entries.

        Returns:
            Tuple of (indices, features, locations, patient_ids) for the
            selected nearest neighbours, each of shape (B,) or (B, D).
        """
        output_normed = torch.nn.functional.normalize(z, dim=1)
        bank_normed = torch.nn.functional.normalize(self.queue, dim=1)
        similarity_matrix = torch.einsum("nd,md->nm", output_normed, bank_normed)

        index_nearest_neighbours = torch.argmax(similarity_matrix, dim=1)
        nearest_neighbours = torch.index_select(self.queue, dim=0, index=index_nearest_neighbours)
        nearest_neighbours_loc = torch.index_select(self.queue_loc, dim=0, index=index_nearest_neighbours)
        nearest_neighbours_pat = torch.index_select(self.queue_pat, dim=0, index=index_nearest_neighbours)

        if context_aware:
            for i in range(z.size(0)):
                same_location_mask = self.queue_loc.eq(loc[i])
                same_patient_mask = self.queue_pat.eq(pat_name[i])
                same_patient_and_location_mask = same_patient_mask & same_location_mask

                if same_patient_and_location_mask.any():
                    nn_indices = torch.nonzero(same_patient_and_location_mask).flatten()
                    nn_similarities = similarity_matrix[i, nn_indices]
                    max_similarity_index = torch.argmax(nn_similarities)
                    nn_index = nn_indices[max_similarity_index]

                    index_nearest_neighbours[i] = nn_index
                    nearest_neighbours[i] = self.queue[nn_index]
                    nearest_neighbours_loc[i] = self.queue_loc[nn_index]
                    nearest_neighbours_pat[i] = self.queue_pat[nn_index]

        return index_nearest_neighbours, nearest_neighbours, nearest_neighbours_loc, nearest_neighbours_pat

    def forward(self, x):
        return self.model(x)

    def encode(self, x):
        return self.model.encode(x).flatten(start_dim=1)

    def shared_step(self, batch, context_aware, sum_samples=True, mode='train', vis=False, ano=False):

        (x_a, x_b), loc, pat_num, pat_name = process_batch_for_nnclr(batch)

        proj_a, z_a, pred_a = self.model(x_a)
        proj_b, z_b, pred_b = self.model(x_b)

        idx_a, nn_a, loc_a, pat_a = self.find_nn(z_a, loc, pat_name, context_aware)
        _, nn_b, loc_b, pat_b = self.find_nn(z_b, loc, pat_name, context_aware)

        nnclr_loss = 0.5 * (self.criterion(pred_a, nn_b) + self.criterion(pred_b, nn_a))

        loss_dict = {
            f'{mode}/loss': nnclr_loss
        }

        self.dequeue_and_enqueue(z_a, loc, pat_name)

        if torch.isnan(nnclr_loss):
            print(batch['patient_name'])
            print('loss nan', nnclr_loss)
            print(batch['patch_num'])

        if vis is True:
            vis_dict = {f'{mode}_i/input': x_a, f'{mode}_j/input': x_b}
            for key, value in vis_dict.items():
                self.logger.experiment.add_image(key, norm(vutils.make_grid(value[:, :, :, :, 20].to('cpu').detach())),
                                                 self.current_epoch, )

        return nnclr_loss, loss_dict

    def training_step(self, batch, batch_idx, *args, **kwargs):
        mode = 'train'
        vis = bool(batch_idx % self.show_input_every == 0)

        loss, loss_dict = self.shared_step(batch, self.context_aware, sum_samples=True, mode=mode, vis=vis)
        self.log_dict(loss_dict, on_step=False, on_epoch=True)
        if torch.isnan(loss):
            print(batch['patient_name'])
            print('loss nan', loss)
            print(batch['patch_num'])
        return loss

    def validation_step(self, batch, batch_idx, *args, **kwargs):
        mode = 'val'
        vis = bool(batch_idx == 0)
        loss, out_dict = self.shared_step(batch, self.context_aware, mode=mode, vis=vis)
        if torch.isnan(loss):
            print(batch['patient_name'])
            print('loss nan', loss)
            print(batch['patch_num'])
        self.log_dict(out_dict, on_step=False, on_epoch=True)

    def test_step(self, batch, batch_idx, *args, **kwargs):
        mode = 'test'
        vis = bool(batch_idx == 0)
        loss, out_dict = self.shared_step(batch, self.context_aware, mode=mode, vis=vis)
        self.log_dict(out_dict, on_step=False, on_epoch=True)

    def nt_xent_loss_fn(self, z1, z2):
        return self.nt_xent_loss(z1, z2, temperature=self.temperature, norm=True)

    @staticmethod
    def nt_xent_loss(z1, z2, temperature, norm=True, sum_samples=True):
        out = torch.cat([z1, z2], dim=0)
        n_z1 = z1.size(0)
        n_samples = len(out)
        if norm is True:
            normalizer = torch.sum(out ** 2, dim=-1, keepdim=True) ** 0.5
            normalizer[normalizer == 0] = 1
            out = out / normalizer

        cov = torch.mm(out, out.t().contiguous())
        sim_exp = cov / temperature

        mask = ~torch.eye(n_samples, device=sim_exp.device).bool()
        neg_log = sim_exp.masked_select(mask).view(n_samples, -1).logsumexp(dim=-1)

        pos_log = torch.sum(out[:n_z1] * out[n_z1:], dim=-1) / temperature
        pos_log = torch.cat([pos_log, pos_log], dim=0)
        loss = -(pos_log - neg_log)
        if sum_samples is True:
            loss = loss.mean()
        return loss

    def setup(self, stage):
        global_batch_size = self.trainer.world_size * self.hparams.batch_size
        self.train_iters_per_epoch = self.hparams.num_samples // global_batch_size

    def configure_optimizers(self):
        params = exclude_from_wt_decay(self.named_parameters(), weight_decay=self.weight_decay)
        opt = make_optimizer(self.optim, params, self.learning_rate, self.weight_decay)
        if self.scheduler:
            warm_steps = self.warmup_epochs * self.train_iters_per_epoch
            max_steps = self.trainer.max_epochs * self.train_iters_per_epoch
            lin_scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer=opt,
                lr_lambda=linear_warmup_decay(warm_steps, max_steps, cosine=True),
            )

            scheduler = {
                'scheduler': lin_scheduler,
                'interval': 'step',
                'frequency': 1,
            }
            return [opt], [scheduler]
        return [opt], []

    @staticmethod
    def add_model_specific_args(parent_parser):
        parser = ArgumentParser(parents=[parent_parser], add_help=False)
        parser.add_argument("--learning_rate", default=1e-4, type=float)
        parser.add_argument("--num_ft", default=16, type=int)
        parser.add_argument("--z_dim", default=512, type=int)
        parser.add_argument("--scheduler", default=True, type=str2bool, const=True, nargs='?')
        parser.add_argument("--temperature", default=0.5, type=float)
        parser.add_argument("--weight_decay", default=1e-6, type=float)
        parser.add_argument("--warmup_epochs", default=5, type=int)
        parser.add_argument("--model_type",
                            choices=['VGG11', 'VGG13', 'VGG16', 'VGG19', 'resnet18', 'resnet34', 'resnet50', 'CNN3D'],
                            default='resnet18', type=str)
        parser.add_argument("--mlp_norm", default=True, type=str2bool, const=True, nargs='?')
        parser.add_argument("--augmentation",
                            choices=['standard', 'standard-rot', 'standard-blur', 'ce', 'ce-blur', 'ce-no_crop',
                                     'random_crop', 'random_crop-ce'], default='random_crop', type=str)
        parser.add_argument("--queue_size", default=64, type=int)
        parser.add_argument('--context_aware', type=str2bool, nargs='?', const=False, default=False)

        return parser
