/**
 * Leaves the application for another page, such as the identity provider's logout page.
 * A separate module so tests can replace it; jsdom does not implement navigation.
 */
export function navigateTo(url: string): void {
  window.location.assign(url);
}
