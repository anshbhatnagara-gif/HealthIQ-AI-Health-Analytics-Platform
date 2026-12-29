from django.conf import settings
from django.db import models
from django.utils import timezone


class HealthInsightRecord(models.Model):
    """Minimal, owner-scoped history of generated statistical health insights.

    Stores only aggregate statistical evidence and explanatory metadata—never raw
    health records, private notes, or medical report contents.
    """

    class Category(models.TextChoices):
        TREND = 'trend', 'Historical trend'
        PERIOD_COMPARISON = 'period_comparison', 'Period comparison'
        ANOMALY = 'anomaly', 'Statistical outlier'
        CORRELATION = 'correlation', 'Metric correlation'
        PREDICTION = 'prediction', 'Experimental ML forecast'
        CONSISTENCY = 'consistency', 'Recording consistency'
        DATA_SUFFICIENCY = 'data_sufficiency', 'Data sufficiency'

    class Classification(models.TextChoices):
        ORDINARY = 'ordinary_observation', 'Ordinary observation'
        OUTLIER = 'statistical_outlier', 'Statistical outlier'
        INSUFFICIENT = 'insufficient_data', 'Insufficient data'
        UNCERTAIN = 'uncertain_pattern', 'Uncertain pattern'
        SIGNIFICANT_CHANGE = 'significant_change', 'Significant historical change'

    class DeviationSeverity(models.TextChoices):
        NONE = 'none', 'None'
        LOW = 'low', 'Low'
        MODERATE = 'moderate', 'Moderate'
        HIGH = 'high', 'High'

    class Status(models.TextChoices):
        ACTIVE = 'active', 'Active'
        REVIEWED = 'reviewed', 'Reviewed'
        DISMISSED = 'dismissed', 'Dismissed'

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name='health_insights',
    )
    fingerprint = models.CharField(max_length=64, db_index=True)
    category = models.CharField(max_length=32, choices=Category.choices, db_index=True)
    metric_key = models.CharField(max_length=64, db_index=True)
    metric_label = models.CharField(max_length=120)
    unit = models.CharField(max_length=16, blank=True)
    classification = models.CharField(
        max_length=32,
        choices=Classification.choices,
        default=Classification.ORDINARY,
    )
    deviation_severity = models.CharField(
        max_length=16,
        choices=DeviationSeverity.choices,
        default=DeviationSeverity.NONE,
    )
    priority_score = models.FloatField(default=0.0)
    observation_period_label = models.CharField(max_length=120, blank=True)
    title = models.CharField(max_length=200)
    explanation = models.TextField()
    evidence = models.JSONField(default=dict)
    limitations = models.JSONField(default=list)
    status = models.CharField(
        max_length=16,
        choices=Status.choices,
        default=Status.ACTIVE,
        db_index=True,
    )
    occurrence_count = models.PositiveIntegerField(default=1)
    generated_at = models.DateTimeField(default=timezone.now)
    last_seen_at = models.DateTimeField(default=timezone.now)
    reviewed_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ['-priority_score', '-last_seen_at', '-id']
        constraints = [
            models.UniqueConstraint(
                fields=['user', 'fingerprint'],
                name='ai_insight_unique_user_fp',
            ),
        ]
        indexes = [
            models.Index(
                fields=['user', 'status', '-priority_score'],
                name='ai_insight_user_stat_prio_idx',
            ),
            models.Index(
                fields=['user', 'metric_key', 'category'],
                name='ai_insight_user_met_cat_idx',
            ),
        ]

    def __str__(self):
        return f'{self.category}:{self.metric_key} ({self.status})'
