from Src.signert.models.others.cls_only import CLSOnly
from Src.signert.models.others.cls_only_pos import CLSOnlyPos
from Src.signert.models.signert import SignERT

from Src.signert.models.others.silt import SILT_paper
from Src.signert.models.others.spoter import SPOTER_paper

from Src.signert.models.others.encoder_only import EncoderOnly
from Src.signert.models.others.encoder_only_pos import EncoderOnlyPos
from Src.signert.models.others.encoder_only_pos_attmap import EncoderOnlyPosAttmap


from Src.signert.models.others.pose_tgcn import PoseTGCN
from Src.signert.models.others.gcn_bert import GCN_BERT


def get_slr_model(args):

    if args.model_name == "silt":
        slrt_model = SILT_paper(
            num_classes=args.num_classes,
            hidden_dim=args.hidden_dim,
            num_heads=args.num_heads,
            num_layers_1=args.num_layers_1,
            num_layers_2=args.num_layers_2,
            dim_feedforward_encoder=args.dim_feedforward_encoder,
            dim_feedforward_decoder=args.dim_feedforward_decoder,
            dropout=args.dropout,
            norm_first=True,
        )
        args.script_run_model = f"""SILT_paper(num_classes={args.num_classes},
                            hidden_dim={args.hidden_dim},
                            num_heads={args.num_heads},
                            num_layers_1={args.num_layers_1},
                            num_layers_2={args.num_layers_2},
                            dim_feedforward_encoder={args.dim_feedforward_encoder},
                            dim_feedforward_decoder={args.dim_feedforward_decoder},
                            dropout={args.dropout},
                            norm_first={True})"""
    elif args.model_name == "spoter":
        slrt_model = SPOTER_paper(
            num_classes=args.num_classes,
            hidden_dim=args.hidden_dim,
            num_heads=args.num_heads,
            num_layers_1=args.num_layers_1,
            num_layers_2=args.num_layers_2,
            dim_feedforward_encoder=args.dim_feedforward_encoder,
            dim_feedforward_decoder=args.dim_feedforward_decoder,
            dropout=args.dropout,
            norm_first=True,
            batch_first=True,
        )

        args.script_run_model = f"""SPOTER_paper(num_classes={args.num_classes},
                            hidden_dim={args.hidden_dim},
                            num_heads={args.num_heads},
                            num_layers_1=args.num_layers_1,
                            num_layers_2=args.num_layers_2,
                            dim_feedforward_encoder={args.dim_feedforward_encoder},
                            dim_feedforward_decoder={args.dim_feedforward_decoder},
                            dropout={args.dropout},
                            norm_first={True},
                            batch_first = {True})"""
    elif args.model_name == "encoder_only_pos":
        slrt_model = EncoderOnlyPos(
            num_classes=args.num_classes,
            hidden_dim=args.hidden_dim,
            num_heads=args.num_heads,
            num_layers=args.num_layers_1,
            dim_feedforward=args.dim_feedforward_encoder,
            dropout=args.dropout,
            norm_first=True,
            batch_first=True,
            mask_padding=not getattr(args, "legacy_pad_pooling", 0),
        )
        args.script_run_model = f"""EncoderOnlyPos(num_classes={args.num_classes},
                            hidden_dim={args.hidden_dim},
                            num_heads={args.num_heads},
                            num_layers={args.num_layers_1},
                            dim_feedforward={args.dim_feedforward_encoder},
                            dropout={args.dropout},
                            norm_first={True},
                            batch_first={True})"""
    elif args.model_name == "encoder_only":
        slrt_model = EncoderOnly(
            num_classes=args.num_classes,
            hidden_dim=args.hidden_dim,
            num_heads=args.num_heads,
            num_layers=args.num_layers_1,
            dim_feedforward=args.dim_feedforward_encoder,
            dropout=args.dropout,
            norm_first=True,
            batch_first=True,
            mask_padding=not getattr(args, "legacy_pad_pooling", 0),
        )
        args.script_run_model = f"""EncoderOnly(num_classes={args.num_classes},
                            hidden_dim={args.hidden_dim},
                            num_heads={args.num_heads},
                            num_layers={args.num_layers_1},
                            dim_feedforward={args.dim_feedforward_encoder},
                            dropout={args.dropout},
                            norm_first={True},
                            batch_first={True})"""

    elif args.model_name == "encoder_only_pos_attmap":
        slrt_model = EncoderOnlyPosAttmap(
            num_classes=args.num_classes,
            hidden_dim=args.hidden_dim,
            num_heads=args.num_heads,
            num_layers=args.num_layers_1,
            dim_feedforward=args.dim_feedforward_encoder,
            dropout=args.dropout,
            norm_first=True,
            batch_first=True,
            mask_padding=not getattr(args, "legacy_pad_pooling", 0),
        )
        args.script_run_model = f"""EncoderOnlyPosAttmap(num_classes={args.num_classes},
                            hidden_dim={args.hidden_dim},
                            num_heads={args.num_heads},
                            num_layers={args.num_layers_1},
                            dim_feedforward={args.dim_feedforward_encoder},
                            dropout={args.dropout},
                            norm_first={True},
                            batch_first={True})"""

    elif args.model_name == "cls_only_pos":
        slrt_model = CLSOnlyPos(
            num_classes=args.num_classes,
            hidden_dim=args.hidden_dim,
            num_heads=args.num_heads,
            num_layers=args.num_layers_1,
            dim_feedforward=args.dim_feedforward_encoder,
            dropout=args.dropout,
            norm_first=True,
            batch_first=True,
        )
        args.script_run_model = f"""CLSOnlyPos(num_classes={args.num_classes},
                            hidden_dim={args.hidden_dim},
                            num_heads={args.num_heads},
                            num_layers={args.num_layers_1},
                            dim_feedforward={args.dim_feedforward_encoder},
                            dropout={args.dropout},
                            norm_first={True},
                            batch_first={True},
                            )"""
    elif args.model_name == "cls_only":
        slrt_model = CLSOnly(
            num_classes=args.num_classes,
            hidden_dim=args.hidden_dim,
            num_heads=args.num_heads,
            num_layers=args.num_layers_1,
            dim_feedforward=args.dim_feedforward_encoder,
            dropout=args.dropout,
            norm_first=True,
            batch_first=True,
        )
        args.script_run_model = f"""CLSOnly(num_classes={args.num_classes},
                            hidden_dim={args.hidden_dim},
                            num_heads={args.num_heads},
                            num_layers={args.num_layers_1},
                            dim_feedforward={args.dim_feedforward_encoder},
                            dropout={args.dropout},
                            norm_first={True},
                            batch_first={True},
                            )"""
    elif args.model_name == "pose_tgcn":
        slrt_model = PoseTGCN(
            num_class=args.num_classes,
            input_feature=100,
            hidden_feature=200,
            num_stage=20,
            p_dropout=args.dropout,
        )
        args.norm_first = 0
        args.script_run_model = f"""POSE-TGCN(num_class={args.num_classes},
                            input_feature=100,
                            hidden_feature=200,
                            num_stage=20,
                            p_dropout={args.dropout})"""
    elif args.model_name == "gcn_bert":
        slrt_model = GCN_BERT(num_classes=args.num_classes, hidden_features=2)
        args.norm_first = 0
        args.script_run_model = f"""GCN_BERT(num_classes={args.num_classes},
                            hidden_features=2)"""
    else:
        args.model_name = "signert"
        slrt_model = SignERT(
            num_classes=args.num_classes,
            hidden_dim=args.hidden_dim,
            num_heads=args.num_heads,
            num_layers=args.num_layers_1,
            dim_feedforward=args.dim_feedforward_encoder,
            dropout=args.dropout,
            norm_first=True,
            batch_first=True,
            mask_padding=not getattr(args, "legacy_pad_pooling", 0),
            gate_mode=getattr(args, "gate_mode", "mlp"),
        )
        args.script_run_model = f"""SignERT(num_classes={args.num_classes},
                            hidden_dim={args.hidden_dim},
                            num_heads={args.num_heads},
                            num_layers={args.num_layers_1},
                            dim_feedforward={args.dim_feedforward_encoder},
                            dropout={args.dropout},
                            norm_first={True},
                            batch_first={True},
                            )"""

    return slrt_model, args
