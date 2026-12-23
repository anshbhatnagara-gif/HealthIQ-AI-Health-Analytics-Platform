from django.db.models.signals import post_delete
from django.dispatch import receiver

from .models import HealthReport


@receiver(post_delete, sender=HealthReport)
def delete_health_report_file(sender, instance, **kwargs):
    if instance.file:
        instance.file.delete(save=False)
