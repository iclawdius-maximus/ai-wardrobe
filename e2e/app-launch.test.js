const { describe, it, expect } = require('@jest/globals');

describe('App Launch', () => {
  it('should launch and display login screen', async () => {
    // Wait for the app to fully load
    await argent.sleep(3000);
    
    // Get the current screen description
    const screen = await argent.describe();
    
    // Check if we're on the login screen by looking for key elements
    const hasLoginButton = screen.includes('Login') || screen.includes('Sign In');
    const hasSignUpButton = screen.includes('Sign Up') || screen.includes('Create Account');
    
    expect(hasLoginButton || hasSignUpButton).toBe(true);
  });
});