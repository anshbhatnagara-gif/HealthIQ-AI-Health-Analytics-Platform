from django.urls import path

from .views import (
    account_settings,
    dashboard,
    edit_profile,
    logout_view,
    profile,
    resend_verification,
    verification_success,
)


app_name = 'accounts'

urlpatterns = [
    path('dashboard/', dashboard, name='dashboard'),
    path('accounts/profile/', profile, name='profile'),
    path('accounts/profile/edit/', edit_profile, name='edit-profile'),
    path('accounts/settings/', account_settings, name='account-settings'),
    path('accounts/logout/', logout_view, name='logout'),
    path(
        'accounts/verification/resend/',
        resend_verification,
        name='resend-verification',
    ),
    path(
        'accounts/verification/success/',
        verification_success,
        name='verification-success',
    ),
]
