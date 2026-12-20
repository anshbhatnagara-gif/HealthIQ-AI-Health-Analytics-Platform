from django.contrib import admin
from .models import HealthProfile


@admin.register(HealthProfile)
class HealthProfileAdmin(admin.ModelAdmin):
    list_display = ('user', 'gender', 'blood_group', 'updated_at')
    list_filter = ('gender', 'blood_group')
    search_fields = ('user__email', 'user__full_name')
