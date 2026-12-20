from datetime import date
from decimal import Decimal

from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse

from .models import HealthProfile


class HealthProfileTests(TestCase):
    def setUp(self):
        self.password = 'Strong-Health-Password-123!'
        self.user = get_user_model().objects.create_user(
            email='health@example.com',
            password=self.password,
            full_name='Health Member',
        )
        self.other_user = get_user_model().objects.create_user(
            email='other-health@example.com',
            password=self.password,
            full_name='Other Health Member',
        )

    def login(self, user=None):
        user = user or self.user
        self.client.login(email=user.email, password=self.password)

    def test_detail_requires_login(self):
        response = self.client.get(reverse('health_profiles:detail'))

        self.assertEqual(response.status_code, 302)
        self.assertIn(reverse('login'), response.url)

    def test_detail_creates_empty_profile_and_shows_incomplete_message(self):
        self.login()

        response = self.client.get(reverse('health_profiles:detail'))

        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, 'health_profiles/health_profile.html')
        self.assertContains(response, 'Your health profile is incomplete')
        self.assertTrue(HealthProfile.objects.filter(user=self.user).exists())

    def test_edit_profile_saves_core_and_optional_information(self):
        self.login()

        response = self.client.post(
            reverse('health_profiles:edit'),
            {
                'date_of_birth': '1995-06-15',
                'gender': 'prefer_not_to_say',
                'height_cm': '175',
                'weight_kg': '70',
                'blood_group': 'o_positive',
                'allergies': 'Pollen',
                'medical_conditions': 'None',
                'medications': 'None',
            },
        )

        self.assertRedirects(response, reverse('health_profiles:detail'))
        profile = HealthProfile.objects.get(user=self.user)
        self.assertEqual(profile.date_of_birth, date(1995, 6, 15))
        self.assertEqual(profile.height_cm, Decimal('175'))
        self.assertEqual(profile.weight_kg, Decimal('70'))
        self.assertEqual(profile.bmi, Decimal('22.9'))
        self.assertTrue(profile.is_complete)

    def test_bmi_is_displayed_for_valid_height_and_weight(self):
        self.login()
        profile = HealthProfile.objects.create(
            user=self.user,
            height_cm=Decimal('180'),
            weight_kg=Decimal('81'),
        )

        response = self.client.get(reverse('health_profiles:detail'))

        self.assertEqual(profile.bmi, Decimal('25.0'))
        self.assertContains(response, '25.0')
        self.assertContains(response, 'Informational screening metric')

    def test_bmi_is_unavailable_when_height_or_weight_is_missing(self):
        self.login()
        HealthProfile.objects.create(user=self.user, height_cm=Decimal('180'))

        response = self.client.get(reverse('health_profiles:detail'))

        self.assertContains(response, 'Unavailable')

    def test_invalid_height_is_rejected(self):
        self.login()

        response = self.client.post(
            reverse('health_profiles:edit'),
            {
                'date_of_birth': '',
                'gender': '',
                'height_cm': '301',
                'weight_kg': '70',
                'blood_group': '',
                'allergies': '',
                'medical_conditions': '',
                'medications': '',
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Ensure this value is less than or equal to 300')

    def test_future_date_of_birth_is_rejected(self):
        self.login()

        response = self.client.post(
            reverse('health_profiles:edit'),
            {
                'date_of_birth': '2999-01-01',
                'gender': '',
                'height_cm': '',
                'weight_kg': '',
                'blood_group': '',
                'allergies': '',
                'medical_conditions': '',
                'medications': '',
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Date of birth must be before today')

    def test_health_profile_is_isolated_to_request_user(self):
        profile = HealthProfile.objects.create(
            user=self.other_user,
            height_cm=Decimal('160'),
            weight_kg=Decimal('55'),
            allergies='Other-user allergy',
        )
        self.login()

        response = self.client.get(reverse('health_profiles:detail'))

        self.assertNotContains(response, 'Other-user allergy')
        self.assertEqual(
            HealthProfile.objects.get(user=self.user).user,
            self.user,
        )
        self.assertNotEqual(profile.user, self.user)
