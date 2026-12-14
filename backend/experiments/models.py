from django.db import models
import uuid
# Create your models here.

class ExperimentRun(models.Model):
    class Status(models.TextChoices):
        PENDING="PENDING","Pending"
        RUNNING="RUNNING","Running"
        COMPLETED="COMPLETED","Completed"
        FAILED="FAILED","Failed"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    name = models.CharField(max_length=120, default="Breast Cancer 4-Qubit VQC")
    dataset_name = models.CharField(max_length=100, default="breast_cancer")
    n_qubits = models.PositiveSmallIntegerField(default=4)
    n_layers = models.PositiveSmallIntegerField(default=2)
    epochs = models.PositiveSmallIntegerField(default=25)
    learning_rate = models.FloatField(default=0.03)
    backend_name = models.CharField(max_length=50, default="lightning.qubit")

    status = models.CharField(max_length=15, choices=Status.choices, default=Status.PENDING)
    current_epoch = models.PositiveSmallIntegerField(default=0)
    loss_history = models.JSONField(default=list)
    error_message = models.TextField(blank=True)

    preprocessor_path = models.CharField(max_length=255, blank=True)
    model_weights_path = models.CharField(max_length=255, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.name} ({self.status})"


class BenchmarkResult(models.Model):
    experiment = models.OneToOneField(
        ExperimentRun, on_delete=models.CASCADE, related_name="benchmark"
    )
    comparison_table = models.JSONField(default=list)
    roc_curves = models.JSONField(default=dict)
    circuit_svg = models.TextField(blank=True)