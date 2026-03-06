import torch
import esm
import logging
from transformers import T5EncoderModel, T5Tokenizer
from .model_registry import ModelRegistry
from .config import DEVICE, PRIMARY_MODEL, FALLBACK_MODEL, EMERGENCY_MODEL

# =========================================================
# Logger Setup
# =========================================================

logger = logging.getLogger("embedding-service")

logger.info("MODEL_MANAGER MODULE IMPORTED")


class ModelManager:

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.models = {}

        self.registry = ModelRegistry()

        # register models
        self.registry.register("esm2", self._load_esm2)
        self.registry.register("prott5", self._load_prott5)

        logger.info(f"Using device: {self.device}")
        logger.info("ModelManager initialized")

    # =========================================================
    # Registry Loader Functions
    # =========================================================

    def _load_esm2(self):

        logger.info("Registry loader → ESM2 650M")

        model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()

        model = model.to(self.device)
        model.eval()

        return model, alphabet


    def _load_prott5(self):

        logger.info("Registry loader → ProtT5")

        tokenizer = T5Tokenizer.from_pretrained(
            "Rostlab/prot_t5_xl_uniref50",
            do_lower_case=False
        )

        model = T5EncoderModel.from_pretrained(
            "Rostlab/prot_t5_xl_uniref50",
            torch_dtype=torch.float32
        )

        model = model.to("cpu")
        model.eval()

        return model, tokenizer

    # =========================================================
    # Model Loader
    # =========================================================
    def _load_model(self, model_name):

        if model_name in self.models:
            logger.info(f"Model already loaded: {model_name}")
            return self.models[model_name]

        logger.info(f"Loading model: {model_name}")

        # ===============================
        # Registry Based Loading
        # ===============================

        if model_name in ["esm2", "prott5"]:

            loader = self.registry.get(model_name)

            model_objects = loader()

            self.models[model_name] = model_objects

            logger.info(f"Loaded via registry: {model_name}")

            return model_objects

        # -------------------------
        # ESM2 Models
        # -------------------------
        if model_name == "esm2_650m":

            model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
            model = model.to(self.device)
            model.eval()

            self.models[model_name] = (model, alphabet)

            logger.info("Loaded ESM2 650M")

            return self.models[model_name]

        elif model_name == "esm2_150m":

            model, alphabet = esm.pretrained.esm2_t30_150M_UR50D()
            model = model.to(self.device)
            model.eval()

            self.models[model_name] = (model, alphabet)

            logger.info("Loaded ESM2 150M")

            return self.models[model_name]

        elif model_name == "esm2_8m":

            model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
            model = model.to(self.device)
            model.eval()

            self.models[model_name] = (model, alphabet)

            logger.info("Loaded ESM2 8M")

            return self.models[model_name]

        # -------------------------
        # ProtT5-XL
        # -------------------------
        elif model_name == "prott5":

            logger.info("Loading ProtT5-XL on CPU")

            tokenizer = T5Tokenizer.from_pretrained(
                "Rostlab/prot_t5_xl_uniref50",
                do_lower_case=False
            )

            model = T5EncoderModel.from_pretrained(
                "Rostlab/prot_t5_xl_uniref50",
                torch_dtype=torch.float32
            )

            model = model.to("cpu")
            model.eval()

            self.models["prott5"] = (model, tokenizer)

            logger.info("ProtT5-XL loaded successfully")

            return self.models["prott5"]

        else:
            raise ValueError(f"Unknown model: {model_name}")

    # =========================================================
    # ESM Inference
    # =========================================================
    def _run_esm(self, model, alphabet, sequences):

        logger.info(f"Running ESM inference | batch_size={len(sequences)}")

        batch_converter = alphabet.get_batch_converter()
        batch_labels, batch_strs, batch_tokens = batch_converter(
            [(str(i), seq) for i, seq in enumerate(sequences)]
        )

        batch_tokens = batch_tokens.to(self.device)

        with torch.no_grad():
            results = model(batch_tokens, repr_layers=[model.num_layers])

        token_representations = results["representations"][model.num_layers]

        sequence_embeddings = []

        for i, seq in enumerate(sequences):
            seq_len = len(seq)
            embedding = token_representations[i, 1:seq_len + 1].mean(0)
            sequence_embeddings.append(embedding)

        logger.info("ESM inference completed")

        return torch.stack(sequence_embeddings)

    # =========================================================
    # ProtT5 Inference
    # =========================================================
    def _run_prott5(self, model, tokenizer, sequences):

        logger.info(f"Running ProtT5 inference | batch_size={len(sequences)}")

        sequences = [" ".join(seq) for seq in sequences]

        tokens = tokenizer(
            sequences,
            return_tensors="pt",
            padding=True,
            truncation=True
        )

        tokens = {k: v.to("cpu") for k, v in tokens.items()}

        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=self.device == "cuda"):
                outputs = model(**tokens)

        embeddings = outputs.last_hidden_state.mean(dim=1)

        logger.info("ProtT5 inference completed")

        return embeddings

    # =========================================================
    # Safe Inference (Production Entry Point)
    # =========================================================
    def safe_inference(self, sequences, model_choice="auto"):

        logger.info(f"safe_inference called | model_choice={model_choice}")

        # ===============================
        # AUTO ROUTER
        # ===============================

        if model_choice == "auto":
            model_choice = PRIMARY_MODEL

        # ===============================
        # PRIMARY MODEL (ESM2 650M)
        # ===============================

        if model_choice == "esm2":

            try:

                model, alphabet = self._load_model(PRIMARY_MODEL)

                embeddings = self._run_esm(model, alphabet, sequences)

                logger.info(f"Model used: {PRIMARY_MODEL}")

                return {
                    "sequence_embeddings": embeddings,
                    "model_used": PRIMARY_MODEL
                }

            except RuntimeError as e:

                if "out of memory" in str(e).lower():

                    torch.cuda.empty_cache()

                    logger.warning("650M OOM → Falling back to 150M")

                    try:

                        model, alphabet = self._load_model(FALLBACK_MODEL)

                        embeddings = self._run_esm(model, alphabet, sequences)

                        logger.info(f"Model used: {FALLBACK_MODEL}")

                        return {
                            "sequence_embeddings": embeddings,
                            "model_used": FALLBACK_MODEL
                        }

                    except RuntimeError:

                        logger.warning("150M failed → Falling back to 8M")

                        try:

                            model, alphabet = self._load_model(EMERGENCY_MODEL)

                            embeddings = self._run_esm(model, alphabet, sequences)

                            logger.info(f"Model used: {EMERGENCY_MODEL}")

                            return {
                                "sequence_embeddings": embeddings,
                                "model_used": EMERGENCY_MODEL
                            }

                        except RuntimeError:

                            logger.warning("8M failed → Falling back to ProtT5")

                            model, tokenizer = self._load_model("prott5")

                            embeddings = self._run_prott5(model, tokenizer, sequences)

                            logger.info("Model used: prott5_xl_uniref50")

                            return {
                                "sequence_embeddings": embeddings,
                                "model_used": "prott5_xl_uniref50"
                            }

                raise e

        # ===============================
        # DIRECT ProtT5 REQUEST
        # ===============================

        if model_choice == "prott5":

            try:

                model, tokenizer = self._load_model("prott5")

                embeddings = self._run_prott5(model, tokenizer, sequences)

                logger.info("Direct ProtT5 request executed")

                return {
                    "sequence_embeddings": embeddings,
                    "model_used": "prott5_xl_uniref50"
                }

            except RuntimeError as e:

                logger.error(f"ProtT5 inference failed: {str(e)}")

                raise e
            
    