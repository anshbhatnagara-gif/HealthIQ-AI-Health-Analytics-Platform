from django.urls import path

from .views import (
    account_settings,
    delete_account,
    dashboard,
    edit_profile,
    export_personal_data,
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
    path('accounts/settings/export/', export_personal_data, name='export-data'),
    path('accounts/settings/delete/', delete_account, name='delete-account'),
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
