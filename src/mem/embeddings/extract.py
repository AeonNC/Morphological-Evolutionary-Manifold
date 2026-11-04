"""Embedding extraction with full provenance."""
from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from PIL import Image

from mem.embeddings.schema import EmbeddingRecord
from mem.models.wrapper import MEMRepresentationModel


class EmbeddingExtractor:
    """Extract embeddings with provenance."""

    def __init__(
        self,
        model: MEMRepresentationModel,
        device: str = "cpu",
    ) -> None:
        """Initialize extractor.

        Args:
            model: Trained model.
            device: Device to use.
        """
        self.model = model
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def extract_from_image(
        self,
        image: Image.Image,
        source_record: Dict[str, Any],
        model_run_id: str = "",
        model_checkpoint_hash: str = "",
    ) -> EmbeddingRecord:
        """Extract embedding from a single image.

        Args:
            image: Input image.
            source_record: Source record with provenance.
            model_run_id: Model run ID.
            model_checkpoint_hash: Model checkpoint hash.

        Returns:
            EmbeddingRecord with full provenance.
        """
        # Preprocess image
        img_array = np.array(image)
        img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).float() / 255.0
        img_tensor = img_tensor.unsqueeze(0).to(self.device)

        # Forward pass
        output = self.model(img_tensor)

        # Compute uncertainty (predictive entropy)
        uncertainty = None
        if output.logits:
            # Use first task's logits for uncertainty
            first_task = list(output.logits.keys())[0]
            logits = output.logits[first_task]
            probs = torch.softmax(logits, dim=-1)
            entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1)
            uncertainty = float(entropy.mean().item())

        # Build embedding record
        embedding_vector = output.embeddings.squeeze(0).cpu().numpy().tolist()
        contrastive_vector = output.contrastive_embeddings.squeeze(0).cpu().numpy().tolist()

        # Task logits and probabilities
        task_logits = {}
        task_probs = {}
        for task_name, logits in output.logits.items():
            task_logits[task_name] = logits.squeeze(0).cpu().numpy().tolist()
            probs = torch.softmax(logits, dim=-1)
            task_probs[task_name] = probs.squeeze(0).cpu().numpy().tolist()

        record = EmbeddingRecord(
            embedding_id=f"emb_{hashlib.sha256(source_record.get('record_id', '').encode()).hexdigest()[:12]}",
            record_id=source_record.get("record_id", ""),
            dataset_name=source_record.get("dataset_name", ""),
            dataset_version=source_record.get("dataset_version", ""),
            source_image_id=source_record.get("source_image_id", ""),
            parent_image_id=source_record.get("parent_image_id", ""),
            patient_id=source_record.get("patient_id"),
            subject_id=source_record.get("subject_id"),
            specimen_id=source_record.get("specimen_id"),
            slide_id=source_record.get("slide_id"),
            field_id=source_record.get("field_id"),
            cell_id=source_record.get("cell_id"),
            split=source_record.get("split", ""),
            split_lock_id=source_record.get("split_lock_id", ""),
            patch_source=source_record.get("patch_source", ""),
            patch_path=source_record.get("patch_path", ""),
            patch_file_sha256=source_record.get("patch_file_sha256", ""),
            preprocessing_branch=source_record.get("preprocessing_branch", "raw"),
            preprocessing_config_hash=source_record.get("preprocessing_config_hash", ""),
            quality_status=source_record.get("quality_status", "OK"),
            model_run_id=model_run_id,
            model_checkpoint_hash=model_checkpoint_hash,
            model_config_hash=source_record.get("model_config_hash", ""),
            backbone_name=self.model.backbone_name,
            embedding_dimension=len(embedding_vector),
            embedding_vector=embedding_vector,
            contrastive_embedding_vector=contrastive_vector,
            available_task_logits=task_logits,
            available_task_probabilities=task_probs,
            uncertainty_value=uncertainty,
            ood_status="not_evaluated",
            created_at=datetime.utcnow().isoformat(),
        )

        return record
