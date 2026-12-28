from django.contrib.auth import get_user_model
from django.contrib.auth.tokens import default_token_generator
from django.core import mail
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import RequestFactory, TestCase
from django.urls import reverse
from django.utils import timezone
from django.utils.http import int_to_base36
from unittest.mock import patch

from allauth.account.models import EmailAddress, EmailConfirmation
from allauth.account.internal.flows.password_reset import reset_password
from datetime import datetime, timedelta
from decimal import Decimal
from io import BytesIO
from PIL import Image

from health_records.models import HealthRecord


class UserModelTests(TestCase):
    def test_create_user_uses_normalized_unique_email(self):
        user = get_user_model().objects.create_user(
            email='Patient@Example.com',
            password='test-password-123',
        )

        self.assertEqual(user.email, 'Patient@example.com')
        self.assertEqual(user.USERNAME_FIELD, 'email')
        self.assertFalse(user.is_staff)
        self.assertFalse(user.is_superuser)

    def test_create_user_requires_email(self):
        with self.assertRaises(ValueError):
            get_user_model().objects.create_user(email='', password='test-password-123')

    def test_create_superuser_has_admin_permissions(self):
        user = get_user_model().objects.create_superuser(
            email='admin@example.com',
            password='test-password-123',
        )

        self.assertTrue(user.is_staff)
        self.assertTrue(user.is_superuser)


class AuthenticationUITests(TestCase):
    def setUp(self):
        self.password = 'Strong-Password-123!'

    def create_verified_user(self, email='member@example.com'):
        user = get_user_model().objects.create_user(
            email=email,
            password=self.password,
            full_name='HealthIQ Member',
        )
        EmailAddress.objects.create(
            user=user,
            email=email,
            primary=True,
            verified=True,
        )
        return user

    def test_login_page_loads(self):
        response = self.client.get(reverse('login'))

        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, 'accounts/login.html')

    def test_signup_page_loads(self):
        response = self.client.get(reverse('signup'))

        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, 'accounts/signup.html')

    def test_successful_registration_creates_unverified_user_and_sends_email(self):
        response = self.client.post(
            reverse('signup'),
            {
                'full_name': 'Alex Morgan',
                'email': 'alex@example.com',
                'password1': self.password,
                'password2': self.password,
                'accept_terms': 'on',
                'accept_privacy': 'on',
            },
        )

        self.assertEqual(response.status_code, 302)
        user = get_user_model().objects.get(email='alex@example.com')
        email_address = EmailAddress.objects.get(user=user)
        self.assertEqual(user.full_name, 'Alex Morgan')
        self.assertIsNotNone(user.terms_accepted_at)
        self.assertIsNotNone(user.privacy_accepted_at)
        self.assertFalse(email_address.verified)
        self.assertEqual(len(mail.outbox), 1)

    def test_duplicate_email_rejected(self):
        self.create_verified_user(email='duplicate@example.com')

        response = self.client.post(
            reverse('signup'),
            {
                'full_name': 'Another Person',
                'email': 'duplicate@example.com',
                'password1': self.password,
                'password2': self.password,
                'accept_terms': 'on',
                'accept_privacy': 'on',
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'already exists')
        self.assertEqual(get_user_model().objects.filter(email='duplicate@example.com').count(), 1)

    def test_password_mismatch_rejected(self):
        response = self.client.post(
            reverse('signup'),
            {
                'full_name': 'Alex Morgan',
                'email': 'mismatch@example.com',
                'password1': self.password,
                'password2': 'Different-Password-123!',
                'accept_terms': 'on',
                'accept_privacy': 'on',
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'same password')
        self.assertFalse(get_user_model().objects.filter(email='mismatch@example.com').exists())

    def test_terms_acceptance_is_required(self):
        response = self.client.post(
            reverse('signup'),
            {
                'full_name': 'Alex Morgan',
                'email': 'consent@example.com',
                'password1': self.password,
                'password2': self.password,
                'accept_privacy': 'on',
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'required')
        self.assertFalse(get_user_model().objects.filter(email='consent@example.com').exists())

    def test_invalid_login_rejected(self):
        self.create_verified_user()

        response = self.client.post(
            reverse('login'),
            {'login': 'member@example.com', 'password': 'wrong-password'},
        )

        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, 'accounts/login.html')
        self.assertFalse('_auth_user_id' in self.client.session)

    def test_successful_login_redirects_to_dashboard(self):
        self.create_verified_user()

        response = self.client.post(
            reverse('login'),
            {'login': 'member@example.com', 'password': self.password},
        )

        self.assertRedirects(response, reverse('accounts:dashboard'))

    def test_logout_requires_post_and_ends_session(self):
        self.create_verified_user()
        self.client.login(email='member@example.com', password=self.password)

        get_response = self.client.get(reverse('accounts:logout'))
        self.assertEqual(get_response.status_code, 405)

        post_response = self.client.post(reverse('accounts:logout'))
        self.assertRedirects(post_response, reverse('login'))
        self.assertFalse('_auth_user_id' in self.client.session)

    def test_dashboard_requires_authentication(self):
        response = self.client.get(reverse('accounts:dashboard'))

        self.assertRedirects(
            response,
            f"{reverse('login')}?next={reverse('accounts:dashboard')}",
        )

    def test_mandatory_email_verification_blocks_unverified_login(self):
        user = get_user_model().objects.create_user(
            email='pending@example.com',
            password=self.password,
        )
        EmailAddress.objects.create(
            user=user,
            email='pending@example.com',
            primary=True,
            verified=False,
        )

        response = self.client.post(
            reverse('login'),
            {'login': 'pending@example.com', 'password': self.password},
        )

        self.assertIn(response.status_code, (302, 303))
        self.assertFalse('_auth_user_id' in self.client.session)


class EmailAndPasswordRecoveryTests(TestCase):
    def setUp(self):
        self.password = 'Strong-Password-123!'
        self.new_password = 'Updated-Strong-Password-456!'
        self.request = RequestFactory().post('/accounts/test/')
        self.user = get_user_model().objects.create_user(
            email='recovery@example.com',
            password=self.password,
            full_name='Recovery Member',
        )
        self.email_address = EmailAddress.objects.create(
            user=self.user,
            email='recovery@example.com',
            primary=True,
            verified=False,
        )

    def get_verification_confirmation(self):
        confirmation = self.email_address.send_confirmation(
            self.request,
            signup=True,
        )
        return confirmation

    def get_reset_key(self):
        uidb36 = int_to_base36(self.user.pk)
        key = default_token_generator.make_token(self.user)
        return uidb36, key

    def test_verification_email_is_generated(self):
        confirmation = self.email_address.send_confirmation(
            self.request,
            signup=True,
        )

        self.assertIsNotNone(confirmation)
        self.assertFalse(self.email_address.verified)
        self.assertEqual(len(mail.outbox), 1)
        self.assertIn('Verify', mail.outbox[0].subject)

    def test_verification_link_confirms_email(self):
        confirmation = self.email_address.send_confirmation(
            self.request,
            signup=True,
        )

        response = self.client.get(
            reverse('account_confirm_email', args=[confirmation.key])
        )

        self.email_address.refresh_from_db()
        self.assertEqual(response.status_code, 302)
        self.assertTrue(self.email_address.verified)

    def test_invalid_verification_link_has_safe_error_page(self):
        response = self.client.get(
            reverse('account_confirm_email', args=['invalid-verification-key'])
        )

        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, 'account/email_confirm.html')
        self.assertContains(response, 'invalid or expired')

    def test_already_used_verification_link_is_invalid(self):
        confirmation = self.email_address.send_confirmation(
            self.request,
            signup=True,
        )
        url = reverse('account_confirm_email', args=[confirmation.key])
        self.client.get(url)

        response = self.client.get(url)

        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, 'account/email_confirm.html')

    def test_resend_verification_requires_login_and_sends_email(self):
        get_response = self.client.get(reverse('accounts:resend-verification'))
        self.assertEqual(get_response.status_code, 302)

        self.client.login(email='recovery@example.com', password=self.password)
        post_response = self.client.post(reverse('accounts:resend-verification'))

        self.assertRedirects(post_response, reverse('account_email_verification_sent'))
        self.assertEqual(len(mail.outbox), 1)

    def test_forgot_password_request_does_not_enumerate_accounts(self):
        known_response = self.client.post(
            reverse('account_reset_password'),
            {'email': 'recovery@example.com'},
        )
        mail.outbox.clear()
        unknown_response = self.client.post(
            reverse('account_reset_password'),
            {'email': 'unknown@example.com'},
        )

        self.assertEqual(known_response.status_code, 302)
        self.assertEqual(unknown_response.status_code, 302)
        self.assertEqual(len(mail.outbox), 1)

    def test_password_reset_link_opens_confirmation_page(self):
        uidb36, key = self.get_reset_key()
        reset_url = reverse(
            'account_reset_password_from_key',
            kwargs={'uidb36': uidb36, 'key': key},
        )

        response = self.client.get(reset_url)

        self.assertIn(response.status_code, (200, 302))

    def test_invalid_password_reset_token_has_safe_error_page(self):
        reset_url = reverse(
            'account_reset_password_from_key',
            kwargs={'uidb36': int_to_base36(self.user.pk), 'key': 'invalid-token'},
        )

        response = self.client.get(reset_url)

        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, 'account/password_reset_from_key.html')
        self.assertContains(response, 'invalid or expired')

    def test_expired_password_reset_token_is_rejected(self):
        old_time = datetime.now() - timedelta(days=4)
        with patch.object(default_token_generator, '_now', return_value=old_time):
            uidb36 = int_to_base36(self.user.pk)
            key = default_token_generator.make_token(self.user)

        reset_url = reverse(
            'account_reset_password_from_key',
            kwargs={'uidb36': uidb36, 'key': key},
        )
        response = self.client.get(reset_url)

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'invalid or expired')

    def test_successful_password_reset_and_login(self):
        uidb36, key = self.get_reset_key()
        reset_url = reverse(
            'account_reset_password_from_key',
            kwargs={'uidb36': uidb36, 'key': key},
        )
        reset_response = self.client.get(reset_url)
        self.assertIn(reset_response.status_code, (200, 302))
        reset_password(self.user, self.new_password)

        self.user.refresh_from_db()
        self.assertTrue(self.user.check_password(self.new_password))
        self.assertTrue(
            self.client.login(email='recovery@example.com', password=self.new_password)
        )

    def test_password_reset_token_cannot_be_reused(self):
        uidb36, key = self.get_reset_key()
        reset_url = reverse(
            'account_reset_password_from_key',
            kwargs={'uidb36': uidb36, 'key': key},
        )
        reset_password(self.user, self.new_password)

        reused_response = self.client.get(reset_url)

        self.assertEqual(reused_response.status_code, 200)
        self.assertContains(reused_response, 'invalid or expired')


class UserProfileAndSettingsTests(TestCase):
    def setUp(self):
        self.password = 'Strong-Password-123!'
        self.user = get_user_model().objects.create_user(
            email='profile@example.com',
            password=self.password,
            full_name='Profile Member',
        )
        EmailAddress.objects.create(
            user=self.user,
            email=self.user.email,
            primary=True,
            verified=True,
        )
        self.other_user = get_user_model().objects.create_user(
            email='other@example.com',
            password='Other-Strong-Password-123!',
            full_name='Other Member',
        )
        EmailAddress.objects.create(
            user=self.other_user,
            email=self.other_user.email,
            primary=True,
            verified=True,
        )

    def make_image(self, name='avatar.png', content_type='image/png'):
        output = BytesIO()
        Image.new('RGB', (32, 32), color=(36, 107, 253)).save(output, format='PNG')
        return SimpleUploadedFile(name, output.getvalue(), content_type=content_type)

    def test_profile_requires_authentication(self):
        response = self.client.get(reverse('accounts:profile'))

        self.assertRedirects(
            response,
            f"{reverse('login')}?next={reverse('accounts:profile')}",
        )

    def test_authenticated_profile_access(self):
        self.client.login(email=self.user.email, password=self.password)

        response = self.client.get(reverse('accounts:profile'))

        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, 'accounts/profile.html')
        self.assertContains(response, 'Profile Member')
        self.assertContains(response, 'profile@example.com')

    def test_edit_profile_page_requires_authentication(self):
        response = self.client.get(reverse('accounts:edit-profile'))

        self.assertEqual(response.status_code, 302)

    def test_profile_edit_updates_full_name(self):
        self.client.login(email=self.user.email, password=self.password)

        response = self.client.post(
            reverse('accounts:edit-profile'),
            {'full_name': 'Updated Member'},
        )

        self.assertRedirects(response, reverse('accounts:profile'))
        self.user.refresh_from_db()
        self.assertEqual(self.user.full_name, 'Updated Member')

    def test_profile_photo_upload_is_saved(self):
        self.client.login(email=self.user.email, password=self.password)

        response = self.client.post(
            reverse('accounts:edit-profile'),
            {
                'full_name': 'Profile Member',
                'profile_photo': self.make_image(),
            },
        )

        self.assertRedirects(response, reverse('accounts:profile'))
        self.user.refresh_from_db()
        self.assertTrue(self.user.profile_photo)

    def test_profile_photo_rejects_wrong_mime_type(self):
        self.client.login(email=self.user.email, password=self.password)
        uploaded = SimpleUploadedFile(
            'avatar.txt',
            b'not an image',
            content_type='text/plain',
        )

        response = self.client.post(
            reverse('accounts:edit-profile'),
            {
                'full_name': 'Profile Member',
                'profile_photo': uploaded,
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'JPEG, PNG, or WebP')
        self.user.refresh_from_db()
        self.assertFalse(self.user.profile_photo)

    def test_profile_photo_rejects_invalid_image_content(self):
        self.client.login(email=self.user.email, password=self.password)
        uploaded = SimpleUploadedFile(
            'avatar.png',
            b'not a real png',
            content_type='image/png',
        )

        response = self.client.post(
            reverse('accounts:edit-profile'),
            {
                'full_name': 'Profile Member',
                'profile_photo': uploaded,
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'valid image')

    def test_profile_photo_rejects_oversized_upload(self):
        self.client.login(email=self.user.email, password=self.password)
        uploaded = SimpleUploadedFile(
            'avatar.png',
            b'x' * (5 * 1024 * 1024 + 1),
            content_type='image/png',
        )

        response = self.client.post(
            reverse('accounts:edit-profile'),
            {
                'full_name': 'Profile Member',
                'profile_photo': uploaded,
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, '5 MB')

    def test_profile_view_is_isolated_to_request_user(self):
        self.client.login(email=self.user.email, password=self.password)

        response = self.client.get(reverse('accounts:profile'))

        self.assertContains(response, 'profile@example.com')
        self.assertNotContains(response, 'other@example.com')

    def test_account_settings_requires_authentication(self):
        response = self.client.get(reverse('accounts:account-settings'))

        self.assertEqual(response.status_code, 302)

    def test_password_change_updates_password_and_keeps_session(self):
        self.client.login(email=self.user.email, password=self.password)
        new_password = 'Changed-Strong-Password-789!'

        response = self.client.post(
            reverse('account_change_password'),
            {
                'oldpassword': self.password,
                'password1': new_password,
                'password2': new_password,
            },
        )

        self.assertEqual(response.status_code, 302)
        self.user.refresh_from_db()
        self.assertTrue(self.user.check_password(new_password))
        self.assertIn('_auth_user_id', self.client.session)


class AnalyticsDashboardTests(TestCase):
    def setUp(self):
        user_model = get_user_model()
        self.user = user_model.objects.create_user(
            email='dashboard-owner@example.test',
            password='Dashboard-Test-Password-123!',
            full_name='Dashboard Member',
        )
        EmailAddress.objects.create(
            user=self.user,
            email=self.user.email,
            primary=True,
            verified=True,
        )
        self.other_user = user_model.objects.create_user(
            email='dashboard-other@example.test',
            password='Dashboard-Test-Password-456!',
            full_name='Other Dashboard Member',
        )
        self.client.force_login(self.user)
        self.url = reverse('accounts:dashboard')

    def create_record(
        self,
        record_type,
        *,
        user=None,
        recorded_at=None,
        value=Decimal('72'),
        systolic=120,
        diastolic=80,
        unit=None,
        notes='Synthetic dashboard note',
    ):
        units = {
            HealthRecord.RecordType.BLOOD_PRESSURE: HealthRecord.Unit.MMHG,
            HealthRecord.RecordType.HEART_RATE: HealthRecord.Unit.BPM,
            HealthRecord.RecordType.BLOOD_GLUCOSE: HealthRecord.Unit.MG_DL,
            HealthRecord.RecordType.BODY_TEMPERATURE: HealthRecord.Unit.CELSIUS,
        }
        fields = {
            'user': user or self.user,
            'record_type': record_type,
            'recorded_at': recorded_at or timezone.now() - timedelta(hours=1),
            'unit': unit or units[record_type],
            'notes': notes,
        }
        if record_type == HealthRecord.RecordType.BLOOD_PRESSURE:
            fields.update(
                systolic=systolic,
                diastolic=diastolic,
                measurement_value=None,
            )
        else:
            fields.update(
                systolic=None,
                diastolic=None,
                measurement_value=value,
            )
        return HealthRecord.objects.create(**fields)

    def test_dashboard_integrates_all_four_metric_charts(self):
        for record_type in HealthRecord.RecordType.values:
            self.create_record(record_type)

        response = self.client.get(self.url)

        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, 'dashboard.html')
        self.assertEqual(response.context['total_records'], 4)
        self.assertEqual(
            [section['slug'] for section in response.context['chart_sections']],
            [
                'blood-pressure',
                'heart-rate',
                'blood-glucose',
                'body-temperature',
            ],
        )
        for title in ('Blood Pressure', 'Heart Rate', 'Blood Glucose', 'Body Temperature'):
            with self.subTest(title=title):
                self.assertContains(response, title)
        self.assertContains(response, 'View records')
        self.assertContains(response, 'health-records')
        self.assertContains(response, 'analytics-chart-data-')
        self.assertContains(response, 'not medical advice or a diagnosis')
        self.assertEqual(response.context['health_insights']['period'], 'month')
        self.assertContains(response, 'Period insights')
        self.assertContains(response, 'Recording cadence')

    def test_dashboard_requires_authentication(self):
        self.client.logout()

        response = self.client.get(self.url)

        self.assertRedirects(
            response,
            f"{reverse('login')}?next={self.url}",
        )

    def test_dashboard_displays_repeated_full_name_once(self):
        self.user.full_name = 'Taylor Example Taylor Example'
        self.user.save(update_fields=['full_name'])

        response = self.client.get(self.url)

        self.assertContains(
            response,
            '<h1>Welcome, Taylor Example</h1>',
            html=True,
        )
        self.assertNotContains(response, 'Welcome, Taylor Example Taylor Example')
        self.user.refresh_from_db()
        self.assertEqual(self.user.full_name, 'Taylor Example Taylor Example')

    def test_dashboard_empty_data_shows_helpful_empty_states(self):
        response = self.client.get(self.url)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context['total_records'], 0)
        self.assertEqual(len(response.context['chart_sections']), 4)
        self.assertEqual(
            sum(
                section['payload']['measurement_count']
                for section in response.context['chart_sections']
            ),
            0,
        )
        self.assertEqual(
            response.content.count(b'No measurements in this date range'),
            4,
        )
        self.assertContains(response, 'Add a health record')

    def test_dashboard_filters_records_by_date_range(self):
        in_range = timezone.now() - timedelta(days=5)
        outside_range = timezone.now() - timedelta(days=1)
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            recorded_at=in_range,
            value=Decimal('64'),
        )
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            recorded_at=outside_range,
            value=Decimal('90'),
        )
        date_value = timezone.localdate() - timedelta(days=5)

        response = self.client.get(
            self.url,
            {'start_date': date_value.isoformat(), 'end_date': date_value.isoformat()},
        )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.context['analytics_available'])
        heart_rate = next(
            section
            for section in response.context['chart_sections']
            if section['slug'] == 'heart-rate'
        )
        self.assertEqual(heart_rate['payload']['measurement_count'], 1)
        self.assertEqual(
            heart_rate['plots'][0]['payload']['data'][0]['y'],
            [64.0],
        )

    def test_invalid_date_input_does_not_render_unfiltered_analytics(self):
        self.create_record(HealthRecord.RecordType.HEART_RATE)

        response = self.client.get(self.url, {'start_date': 'not-a-date'})

        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.context['analytics_available'])
        self.assertEqual(response.context['chart_sections'], [])
        self.assertContains(response, 'Enter a valid date')
        self.assertContains(response, 'Check the date range')

    def test_reversed_date_range_is_rejected(self):
        response = self.client.get(
            self.url,
            {
                'start_date': '2026-12-10',
                'end_date': '2026-12-01',
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.context['analytics_available'])
        self.assertEqual(response.context['chart_sections'], [])
        self.assertContains(response, 'start date must be on or before the end date')

    def test_dashboard_accepts_weekly_insight_interval(self):
        date_value = timezone.localdate()
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            recorded_at=timezone.now() - timedelta(hours=1),
            value=Decimal('68'),
        )

        response = self.client.get(
            self.url,
            {
                'period': 'week',
                'start_date': (date_value - timedelta(days=6)).isoformat(),
                'end_date': date_value.isoformat(),
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.context['analytics_available'])
        self.assertEqual(response.context['health_insights']['period'], 'week')

    def test_invalid_insight_interval_does_not_render_analytics(self):
        response = self.client.get(self.url, {'period': 'decade'})

        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.context['analytics_available'])
        self.assertIsNone(response.context['health_insights'])
        self.assertContains(response, 'Select a valid choice')

    def test_dashboard_accepts_yearly_insight_interval(self):
        date_value = timezone.localdate()
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            recorded_at=timezone.now() - timedelta(hours=1),
            value=Decimal('68'),
        )

        response = self.client.get(
            self.url,
            {
                'period': 'year',
                'start_date': date_value.replace(year=date_value.year - 2, month=1, day=1).isoformat(),
                'end_date': date_value.isoformat(),
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.context['analytics_available'])
        self.assertEqual(response.context['health_insights']['period'], 'year')

    def test_dashboard_handles_excessive_date_range_and_overflow_with_form_error(self):
        response = self.client.get(
            self.url,
            {
                'period': 'week',
                'start_date': '1900-01-01',
                'end_date': '2025-12-31',
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.context['analytics_available'])
        self.assertIsNone(response.context['health_insights'])
        self.assertEqual(response.context['chart_sections'], [])
        self.assertContains(response, 'exceeds the maximum of 525')
        self.assertContains(response, 'Check the date range')

        overflow_response = self.client.get(
            self.url,
            {
                'period': 'year',
                'start_date': '0001-01-01',
                'end_date': '0001-12-31',
            },
        )
        self.assertEqual(overflow_response.status_code, 200)
        self.assertFalse(overflow_response.context['analytics_available'])
        self.assertIsNone(overflow_response.context['health_insights'])
        self.assertContains(overflow_response, 'no representable prior period')

    def test_dashboard_data_is_user_scoped_and_excludes_private_notes(self):
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            value=Decimal('65'),
            notes='Owner private dashboard note',
        )
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            user=self.other_user,
            value=Decimal('190'),
            notes='Other private dashboard note',
        )

        response = self.client.get(self.url)
        heart_rate = next(
            section
            for section in response.context['chart_sections']
            if section['slug'] == 'heart-rate'
        )

        self.assertEqual(heart_rate['payload']['measurement_count'], 1)
        self.assertEqual(heart_rate['payload']['summaries'][0]['statistics']['average'], 65.0)
        self.assertNotContains(response, 'Owner private dashboard note')
        self.assertNotContains(response, 'Other private dashboard note')
        self.assertNotContains(response, 'dashboard-other@example.test')
        self.assertNotContains(response, '190.00')
        heart_rate_insights = next(
            item
            for item in response.context['health_insights']['series']
            if item['record_type'] == HealthRecord.RecordType.HEART_RATE
        )
        self.assertEqual(
            sum(point['measurement_count'] for point in heart_rate_insights['points']),
            1,
        )

    def test_dashboard_renders_trend_cards_directions_overlays_and_disclaimer(self):
        # Increasing heart rate (3 points -> overlay added)
        for day_offset, val in ((3, 60), (2, 70), (1, 80)):
            self.create_record(
                HealthRecord.RecordType.HEART_RATE,
                recorded_at=timezone.now() - timedelta(days=day_offset),
                value=Decimal(str(val)),
            )
        # Decreasing glucose (3 points)
        for day_offset, val in ((3, 140), (2, 120), (1, 100)):
            self.create_record(
                HealthRecord.RecordType.BLOOD_GLUCOSE,
                recorded_at=timezone.now() - timedelta(days=day_offset),
                value=Decimal(str(val)),
                unit=HealthRecord.Unit.MG_DL,
            )
        # Stable temperature °C (3 points) + single °F point (separate card, insufficient_data)
        for day_offset, val in ((3, '36.50'), (2, '36.51'), (1, '36.49')):
            self.create_record(
                HealthRecord.RecordType.BODY_TEMPERATURE,
                recorded_at=timezone.now() - timedelta(days=day_offset),
                value=Decimal(val),
                unit=HealthRecord.Unit.CELSIUS,
            )
        self.create_record(
            HealthRecord.RecordType.BODY_TEMPERATURE,
            recorded_at=timezone.now() - timedelta(days=1),
            value=Decimal('98.6'),
            unit=HealthRecord.Unit.FAHRENHEIT,
        )
        # Blood pressure systolic increasing, diastolic decreasing
        for day_offset, sys_val, dia_val in ((3, 120, 90), (2, 130, 85), (1, 140, 80)):
            self.create_record(
                HealthRecord.RecordType.BLOOD_PRESSURE,
                recorded_at=timezone.now() - timedelta(days=day_offset),
                systolic=sys_val,
                diastolic=dia_val,
                unit=HealthRecord.Unit.MMHG,
            )

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Descriptive measurement trends')
        self.assertContains(response, 'not medical advice, a diagnosis')
        self.assertContains(response, 'Blood Pressure — Systolic')
        self.assertContains(response, 'Blood Pressure — Diastolic')

        cards = {
            (c['title'], c['unit']): c
            for c in response.context['trend_cards']
        }
        self.assertEqual(cards[('Heart Rate', 'BPM')]['direction'], 'increasing')
        self.assertEqual(cards[('Blood Glucose', 'mg/dL')]['direction'], 'decreasing')
        self.assertEqual(cards[('Body Temperature', '°C')]['direction'], 'stable')
        self.assertEqual(cards[('Body Temperature', '°F')]['direction'], 'insufficient_data')
        self.assertEqual(cards[('Blood Pressure — Systolic', 'mmHg')]['direction'], 'increasing')
        self.assertEqual(cards[('Blood Pressure — Diastolic', 'mmHg')]['direction'], 'decreasing')

        hr_section = next(
            s for s in response.context['chart_sections'] if s['slug'] == 'heart-rate'
        )
        self.assertEqual(len(hr_section['plots'][0]['payload']['data']), 2)
        self.assertIn('3-point avg', hr_section['plots'][0]['payload']['data'][1]['name'])

    def test_dashboard_trend_cards_respect_date_filters_and_user_isolation(self):
        in_range = timezone.now() - timedelta(days=5)
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            recorded_at=in_range,
            value=Decimal('65'),
            notes='Secret trend owner note',
        )
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            user=self.other_user,
            recorded_at=in_range,
            value=Decimal('195'),
            notes='Secret other user note',
        )
        target_day = timezone.localdate() - timedelta(days=5)
        response = self.client.get(
            self.url,
            {'start_date': target_day.isoformat(), 'end_date': target_day.isoformat()},
        )
        self.assertEqual(response.status_code, 200)
        hr_card = next(
            c for c in response.context['trend_cards']
            if c['record_type'] == HealthRecord.RecordType.HEART_RATE
        )
        self.assertEqual(hr_card['measurement_count'], 1)
        self.assertEqual(hr_card['direction'], 'insufficient_data')
        self.assertEqual(hr_card['data']['first_value'], 65.0)
        self.assertNotContains(response, 'Secret trend owner note')
        self.assertNotContains(response, 'Secret other user note')
        self.assertNotContains(response, '195.00')

        invalid_resp = self.client.get(self.url, {'start_date': 'bad-date'})
        self.assertFalse(invalid_resp.context['analytics_available'])
        self.assertIsNone(invalid_resp.context['health_trends'])
        self.assertEqual(invalid_resp.context['trend_cards'], [])

    def test_dashboard_renders_accessible_theme_toggle_and_bootstrap_script(self):
        response = self.client.get(self.url)

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'data-theme-toggle')
        self.assertContains(response, 'theme-icon-sun')
        self.assertContains(response, 'theme-icon-moon')
        self.assertContains(response, 'aria-label="Switch to dark mode"')
        self.assertContains(response, 'aria-pressed="false"')
        self.assertContains(response, "window.localStorage.getItem('healthiq-theme')")
        self.assertContains(response, "document.documentElement.setAttribute('data-theme', theme)")
        self.assertContains(response, 'static/js/auth.js')
        self.assertContains(response, 'static/js/analytics_dashboard.js')

    def test_dashboard_zero_record_trend_cards_show_insufficient_data_copy(self):
        response = self.client.get(self.url)

        self.assertEqual(response.status_code, 200)
        self.assertContains(
            response,
            'Insufficient data: add at least 3 measurements in this range to calculate a trend direction.',
        )
        self.assertTrue(
            all(card['direction'] == 'insufficient_data' for card in response.context['trend_cards'])
        )

    def test_dashboard_renders_unavailable_percentage_change_for_zero_baseline(self):
        for day_offset, val in ((3, '0.00'), (2, '1.00'), (1, '2.00')):
            self.create_record(
                HealthRecord.RecordType.BODY_TEMPERATURE,
                recorded_at=timezone.now() - timedelta(days=day_offset),
                value=Decimal(val),
                unit=HealthRecord.Unit.CELSIUS,
            )

        response = self.client.get(self.url)

        self.assertEqual(response.status_code, 200)
        temp_c = next(
            card for card in response.context['trend_cards']
            if card['record_type'] == HealthRecord.RecordType.BODY_TEMPERATURE
            and card['unit'] == HealthRecord.Unit.CELSIUS
        )
        self.assertIsNone(temp_c['data']['percentage_change'])
        self.assertContains(response, '<dt>Percent change</dt>', html=True)
        self.assertContains(response, '<dd>Unavailable</dd>', html=True)

    def test_dashboard_fetches_health_records_once_with_shared_dataframe(self):
        for day_offset, val in ((3, 68), (2, 72), (1, 76)):
            self.create_record(
                HealthRecord.RecordType.HEART_RATE,
                recorded_at=timezone.now() - timedelta(days=day_offset),
                value=Decimal(str(val)),
            )

        # Unfiltered: session + user + 1 HealthRecord + 1 HealthReport count + 1 EmailAddress = 5
        with self.assertNumQueries(5) as unfiltered_queries:
            response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        hr_queries = [
            q['sql']
            for q in unfiltered_queries.captured_queries
            if 'health_records_healthrecord' in q['sql']
        ]
        self.assertEqual(len(hr_queries), 1)
        self.assertEqual(response.context['total_records'], 3)

        # Filtered: still exactly 1 HealthRecord query (5 total)
        start_day = (timezone.localdate() - timedelta(days=3)).isoformat()
        end_day = timezone.localdate().isoformat()
        with self.assertNumQueries(5) as filtered_queries:
            filtered_response = self.client.get(
                self.url,
                {'start_date': start_day, 'end_date': end_day, 'period': 'week'},
            )
        self.assertEqual(filtered_response.status_code, 200)
        filtered_hr_queries = [
            q['sql']
            for q in filtered_queries.captured_queries
            if 'health_records_healthrecord' in q['sql']
        ]
        self.assertEqual(len(filtered_hr_queries), 1)
        self.assertEqual(filtered_response.context['total_records'], 3)

    def test_dashboard_renders_advanced_analytics_controls_and_presets(self):
        response = self.client.get(self.url)

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Last 30 days')
        self.assertContains(response, 'Last 90 days')
        self.assertContains(response, 'Last 1 year')
        self.assertContains(response, 'Advanced Analytics: Period &amp; Multi-Metric Comparison')
        self.assertContains(response, 'name="compare_a_start"')
        self.assertContains(response, 'name="compare_a_end"')
        self.assertContains(response, 'name="compare_b_start"')
        self.assertContains(response, 'name="compare_b_end"')
        self.assertContains(response, 'name="compare_mode"')
        for key in (
            'blood_pressure:systolic',
            'blood_pressure:diastolic',
            'heart_rate:value',
            'blood_glucose:value',
            'body_temperature:value:c',
            'body_temperature:value:f',
        ):
            self.assertContains(response, f'value="{key}"')

    def test_dashboard_period_comparison_valid_far_apart_single_hr_query_and_overlap(self):
        # Far-apart Period A (2022) and Period B (2025)
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            recorded_at=timezone.make_aware(datetime(2022, 1, 5, 10, 0), timezone.get_current_timezone()),
            value=Decimal('60'),
            notes='Secret period A note',
        )
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            recorded_at=timezone.make_aware(datetime(2025, 6, 5, 10, 0), timezone.get_current_timezone()),
            value=Decimal('90'),
            notes='Secret period B note',
        )
        # Other user record must stay isolated
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            user=self.other_user,
            recorded_at=timezone.make_aware(datetime(2025, 6, 5, 11, 0), timezone.get_current_timezone()),
            value=Decimal('199'),
            notes='Other user secret note',
        )

        with self.assertNumQueries(5) as queries:
            response = self.client.get(
                self.url,
                {
                    'period': 'year',
                    'compare_a_start': '2022-01-01',
                    'compare_a_end': '2022-01-10',
                    'compare_b_start': '2025-06-01',
                    'compare_b_end': '2025-06-10',
                },
            )
        self.assertEqual(response.status_code, 200)
        hr_queries = [
            q['sql']
            for q in queries.captured_queries
            if 'health_records_healthrecord' in q['sql']
        ]
        self.assertEqual(len(hr_queries), 1)
        self.assertTrue(response.context['analytics_available'])
        self.assertTrue(response.context['advanced_panel_open'])
        self.assertIsNotNone(response.context['period_comparison'])
        self.assertEqual(len(response.context['period_comparison_plots']), 1)
        self.assertContains(response, 'Period A vs. Period B')
        self.assertContains(response, '50.00%')
        self.assertNotContains(response, 'Secret period A note')
        self.assertNotContains(response, 'Secret period B note')
        self.assertNotContains(response, 'Other user secret note')
        self.assertNotContains(response, '199.00')

        # Overlapping range shows overlap warning banner
        overlap_resp = self.client.get(
            self.url,
            {
                'compare_a_start': '2025-06-01',
                'compare_a_end': '2025-06-06',
                'compare_b_start': '2025-06-05',
                'compare_b_end': '2025-06-10',
            },
        )
        self.assertEqual(overlap_resp.status_code, 200)
        self.assertContains(overlap_resp, 'overlap by 2 days')

    def test_dashboard_period_comparison_validation_errors(self):
        cases = (
            (
                {'compare_a_start': '2025-01-01'},
                'Enter both start and end dates for Period A.',
            ),
            (
                {'compare_b_end': '2025-02-10'},
                'Enter both start and end dates for Period B.',
            ),
            (
                {'compare_a_start': '2025-01-01', 'compare_a_end': '2025-01-10'},
                'Enter both Period A and Period B date ranges to compare periods.',
            ),
            (
                {
                    'compare_a_start': '2025-01-10',
                    'compare_a_end': '2025-01-01',
                    'compare_b_start': '2025-02-01',
                    'compare_b_end': '2025-02-10',
                },
                'Period A start date must be on or before Period A end date.',
            ),
            (
                {
                    'compare_a_start': '2025-01-01',
                    'compare_a_end': '2025-01-10',
                    'compare_b_start': '2025-01-01',
                    'compare_b_end': '2025-01-10',
                },
                'Period A and Period B must cover different date ranges.',
            ),
        )
        for params, expected_error in cases:
            with self.subTest(params=params):
                response = self.client.get(self.url, params)
                self.assertEqual(response.status_code, 200)
                self.assertFalse(response.context['analytics_available'])
                self.assertIsNone(response.context['period_comparison'])
                self.assertContains(response, expected_error)

    def test_dashboard_multi_metric_dual_axis_normalized_empty_and_validation(self):
        from analytics_engine.forms import AnalyticsDateRangeForm

        tz = timezone.get_current_timezone()
        d1 = timezone.localdate() - timedelta(days=2)
        d2 = timezone.localdate() - timedelta(days=1)
        for day_val, hr_val, g_val in ((d1, 60, 100), (d2, 80, 100)):
            self.create_record(
                HealthRecord.RecordType.HEART_RATE,
                recorded_at=timezone.make_aware(datetime.combine(day_val, datetime.min.time().replace(hour=10)), tz),
                value=Decimal(str(hr_val)),
            )
            self.create_record(
                HealthRecord.RecordType.BLOOD_GLUCOSE,
                recorded_at=timezone.make_aware(datetime.combine(day_val, datetime.min.time().replace(hour=10)), tz),
                value=Decimal(str(g_val)),
                unit=HealthRecord.Unit.MG_DL,
            )

        # Dual axis with 2 units -> yaxis2 present & still 1 HealthRecord query (5 total)
        with self.assertNumQueries(5) as queries:
            dual_resp = self.client.get(
                self.url,
                {
                    'compare_mode': 'dual_axis',
                    'compare_metrics': ['heart_rate:value', 'blood_glucose:value'],
                },
            )
        self.assertEqual(dual_resp.status_code, 200)
        hr_queries = [
            q['sql']
            for q in queries.captured_queries
            if 'health_records_healthrecord' in q['sql']
        ]
        self.assertEqual(len(hr_queries), 1)
        mm_plot = dual_resp.context['multi_metric_plot']
        self.assertEqual(mm_plot['axis_strategy'], 'dual_axis')
        self.assertIn('yaxis2', mm_plot['payload']['layout'])
        self.assertContains(dual_resp, 'Selected metrics overlay')
        self.assertContains(dual_resp, 'Dual axis (BPM vs. mg/dL)')

        # Normalized mode skips constant-value glucose series (zero variance)
        norm_resp = self.client.get(
            self.url,
            {
                'compare_mode': 'normalized',
                'compare_metrics': ['heart_rate:value', 'blood_glucose:value'],
            },
        )
        self.assertEqual(norm_resp.status_code, 200)
        self.assertContains(norm_resp, 'Normalized (z-score)')
        self.assertContains(norm_resp, 'constant values (zero variance)')

        # Dual-axis with >2 distinct units rejected cleanly
        too_many_units = self.client.get(
            self.url,
            {
                'compare_mode': 'dual_axis',
                'compare_metrics': ['heart_rate:value', 'blood_glucose:value', 'blood_pressure:systolic'],
            },
        )
        self.assertEqual(too_many_units.status_code, 200)
        self.assertFalse(too_many_units.context['analytics_available'])
        self.assertContains(too_many_units, 'Dual-axis mode supports at most two distinct units')

        # Invalid metric key rejected cleanly
        invalid_key_resp = self.client.get(
            self.url,
            {'compare_metrics': ['not:valid']},
        )
        self.assertEqual(invalid_key_resp.status_code, 200)
        self.assertFalse(invalid_key_resp.context['analytics_available'])
        self.assertContains(invalid_key_resp, 'Select a valid choice')

        # Form rejects >6 selected metrics explicitly
        form = AnalyticsDateRangeForm(
            data={
                'compare_mode': 'normalized',
                'compare_metrics': [
                    'blood_pressure:systolic',
                    'blood_pressure:diastolic',
                    'heart_rate:value',
                    'blood_glucose:value',
                    'body_temperature:value:c',
                    'body_temperature:value:f',
                    'extra:key',
                ],
            }
        )
        self.assertFalse(form.is_valid())

        # Empty comparison result in a future-free empty past window
        empty_resp = self.client.get(
            self.url,
            {
                'start_date': '2018-01-01',
                'end_date': '2018-01-10',
                'compare_a_start': '2018-01-01',
                'compare_a_end': '2018-01-05',
                'compare_b_start': '2018-01-06',
                'compare_b_end': '2018-01-10',
            },
        )
        self.assertEqual(empty_resp.status_code, 200)
        self.assertContains(empty_resp, 'No measurements recorded in either Period A or Period B.')

    def test_advanced_panel_stays_closed_for_default_compare_mode_only(self):
        today = timezone.localdate()
        basic_resp = self.client.get(
            self.url,
            {
                'period': 'week',
                'start_date': (today - timedelta(days=6)).isoformat(),
                'end_date': today.isoformat(),
                'compare_mode': 'dual_axis',
            },
        )
        self.assertEqual(basic_resp.status_code, 200)
        self.assertFalse(basic_resp.context['advanced_panel_open'])

        normalized_resp = self.client.get(self.url, {'compare_mode': 'normalized'})
        self.assertEqual(normalized_resp.status_code, 200)
        self.assertTrue(normalized_resp.context['advanced_panel_open'])

        metric_resp = self.client.get(self.url, {'compare_metrics': ['heart_rate:value']})
        self.assertEqual(metric_resp.status_code, 200)
        self.assertTrue(metric_resp.context['advanced_panel_open'])

        partial_date_resp = self.client.get(self.url, {'compare_a_start': '2025-01-01'})
        self.assertEqual(partial_date_resp.status_code, 200)
        self.assertTrue(partial_date_resp.context['advanced_panel_open'])

    def test_dashboard_computes_period_and_multi_metric_comparisons_once(self):
        from analytics_engine.services import (
            compare_date_ranges as real_compare_date_ranges,
            compare_multiple_metrics as real_compare_multiple_metrics,
        )

        tz = timezone.get_current_timezone()
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            recorded_at=timezone.make_aware(datetime(2025, 1, 5, 10, 0), tz),
            value=Decimal('64'),
        )
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            recorded_at=timezone.make_aware(datetime(2025, 2, 5, 10, 0), tz),
            value=Decimal('76'),
        )

        with (
            patch('accounts.views.compare_date_ranges', wraps=real_compare_date_ranges) as mock_period_cmp,
            patch('accounts.views.compare_multiple_metrics', wraps=real_compare_multiple_metrics) as mock_mm_cmp,
            self.assertNumQueries(5) as queries,
        ):
            response = self.client.get(
                self.url,
                {
                    'compare_a_start': '2025-01-01',
                    'compare_a_end': '2025-01-10',
                    'compare_b_start': '2025-02-01',
                    'compare_b_end': '2025-02-10',
                    'compare_metrics': ['heart_rate:value'],
                    'compare_mode': 'dual_axis',
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(mock_period_cmp.call_count, 1)
        self.assertEqual(mock_mm_cmp.call_count, 1)
        hr_queries = [
            q['sql']
            for q in queries.captured_queries
            if 'health_records_healthrecord' in q['sql']
        ]
        self.assertEqual(len(hr_queries), 1)
        self.assertEqual(len(response.context['period_comparison_plots']), 1)
        self.assertIsNotNone(response.context['multi_metric_plot'])

    def test_previous_period_comparison_card_shows_percentage_change_and_zero_baseline_fallback(self):
        tz = timezone.get_current_timezone()
        start_day = timezone.localdate() - timedelta(days=3)
        end_day = timezone.localdate() - timedelta(days=2)

        # Heart rate: previous 80.0 -> current 100.0 (+25.00%)
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            recorded_at=timezone.make_aware(datetime.combine(start_day - timedelta(days=1), datetime.min.time().replace(hour=10)), tz),
            value=Decimal('80'),
        )
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            recorded_at=timezone.make_aware(datetime.combine(start_day, datetime.min.time().replace(hour=10)), tz),
            value=Decimal('100'),
        )
        # Body temperature °C: previous 0.0 -> current 2.0 (% change unavailable)
        self.create_record(
            HealthRecord.RecordType.BODY_TEMPERATURE,
            recorded_at=timezone.make_aware(datetime.combine(start_day - timedelta(days=1), datetime.min.time().replace(hour=10)), tz),
            value=Decimal('0.00'),
            unit=HealthRecord.Unit.CELSIUS,
        )
        self.create_record(
            HealthRecord.RecordType.BODY_TEMPERATURE,
            recorded_at=timezone.make_aware(datetime.combine(start_day, datetime.min.time().replace(hour=10)), tz),
            value=Decimal('2.00'),
            unit=HealthRecord.Unit.CELSIUS,
        )

        response = self.client.get(
            self.url,
            {
                'start_date': start_day.isoformat(),
                'end_date': end_day.isoformat(),
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, '25.00%')
        self.assertContains(response, '% change unavailable')
