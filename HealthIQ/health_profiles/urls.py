from django.urls import path

from .views import edit_health_profile, health_profile


app_name = 'health_profiles'

urlpatterns = [
    path('', health_profile, name='detail'),
    path('edit/', edit_health_profile, name='edit'),
]
