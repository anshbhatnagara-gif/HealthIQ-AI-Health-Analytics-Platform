from django.contrib import admin

from .models import HealthRecord


@admin.register(HealthRecord)
class HealthRecordAdmin(admin.ModelAdmin):
    list_display = ('record_type', 'recorded_at', 'user_id', 'created_at')
    list_filter = ('record_type', 'recorded_at')
    search_fields = ('=user__pk',)
    date_hierarchy = 'recorded_at'
    readonly_fields = ('created_at', 'updated_at')
