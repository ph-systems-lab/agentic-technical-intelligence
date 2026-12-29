/**
 * Remembers that this browser has signed in to the application before, across reloads and later
 * visits. When such a browser has no valid session, the login page offers provider sign-out, because
 * the identity provider may still remember the engineer.
 *
 * This is sign-in history only: the application cannot know whether a provider session exists or
 * has ended, so the flag is never cleared, not even after a provider logout, which the engineer may
 * abandon. Only a flag is stored: no session, token, or provider details.
 *
 * Storage may be unavailable, for example when site data is blocked; provider sign-out is then
 * offered only until the page is reloaded.
 */
const STORAGE_KEY = "ati.signedInBefore";

export function rememberSignIn(): void {
  try {
    localStorage.setItem(STORAGE_KEY, "1");
  } catch {
    // Storage is unavailable; see the module comment.
  }
}

export function hasSignedInBefore(): boolean {
  try {
    return localStorage.getItem(STORAGE_KEY) !== null;
  } catch {
    return false;
  }
}
