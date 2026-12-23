from importlib import import_module

from django.apps import AppConfig


class ReportAnalyzerConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'report_analyzer'

    def ready(self):
        import_module('report_analyzer.signals')
