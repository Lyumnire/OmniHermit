/**
 * AuthDialog — 登录/注册切换弹窗。
 *
 * 使用 shadcn/ui Dialog（@base-ui/react/dialog），
 * Liquid Crystal 风格的毛玻璃面板。
 */

import { useState, useCallback, type FormEvent } from 'react';
import { Loader2 } from 'lucide-react';
import {
  Dialog, DialogContent, DialogHeader, DialogTitle, DialogDescription,
} from '@/components/ui/dialog';
import { useAuth } from '@/context/AuthContext';

interface AuthDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

export function AuthDialog({ open, onOpenChange }: AuthDialogProps) {
  const { login, register } = useAuth();
  const [mode, setMode] = useState<'login' | 'register'>('login');
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [error, setError] = useState('');
  const [submitting, setSubmitting] = useState(false);

  const resetForm = useCallback(() => {
    setUsername('');
    setPassword('');
    setConfirmPassword('');
    setError('');
    setMode('login');
  }, []);

  const handleOpenChange = useCallback((isOpen: boolean) => {
    if (!isOpen) resetForm();
    onOpenChange(isOpen);
  }, [onOpenChange, resetForm]);

  const handleSubmit = useCallback(async (e: FormEvent) => {
    e.preventDefault();
    setError('');

    if (!username.trim() || !password) {
      setError('请填写所有字段');
      return;
    }

    if (mode === 'register' && password !== confirmPassword) {
      setError('两次密码不一致');
      return;
    }

    setSubmitting(true);
    try {
      if (mode === 'login') {
        await login(username.trim(), password);
      } else {
        await register(username.trim(), password);
      }
      handleOpenChange(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : '操作失败');
    } finally {
      setSubmitting(false);
    }
  }, [username, password, confirmPassword, mode, login, register, handleOpenChange]);

  return (
    <Dialog open={open} onOpenChange={handleOpenChange}>
      <DialogContent
        style={{
          background: 'rgba(255,255,255,0.82)',
          backdropFilter: 'blur(24px)',
          WebkitBackdropFilter: 'blur(24px)',
          border: '1px solid rgba(255,255,255,0.6)',
          borderRadius: '20px',
          boxShadow: '0 16px 64px rgba(0,0,0,0.1)',
          padding: '32px',
          maxWidth: '380px',
        }}
        showCloseButton
      >
        <DialogHeader>
          <DialogTitle
            style={{
              fontSize: '20px',
              fontWeight: 600,
              color: '#1e293b',
              textAlign: 'center',
              letterSpacing: '-0.01em',
            }}
          >
            {mode === 'login' ? '欢迎回来' : '创建账号'}
          </DialogTitle>
          <DialogDescription
            style={{
              fontSize: '14px',
              color: '#94a3b8',
              textAlign: 'center',
            }}
          >
            {mode === 'login' ? '登录以使用完整功能' : '注册后即可开始使用'}
          </DialogDescription>
        </DialogHeader>

        <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: '16px', marginTop: '8px' }}>
          {/* Username */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
            <label style={{ fontSize: '13px', fontWeight: 500, color: '#475569' }}>用户名</label>
            <input
              type="text"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              placeholder="输入用户名"
              autoFocus
              style={{
                height: '40px',
                padding: '0 14px',
                fontSize: '14px',
                borderRadius: '12px',
                border: '1px solid rgba(148,163,184,0.25)',
                background: 'rgba(255,255,255,0.6)',
                outline: 'none',
                color: '#1e293b',
                transition: 'border-color 0.2s',
              }}
              onFocus={(e) => { e.currentTarget.style.borderColor = 'rgba(99,102,241,0.4)'; }}
              onBlur={(e) => { e.currentTarget.style.borderColor = 'rgba(148,163,184,0.25)'; }}
            />
          </div>

          {/* Password */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
            <label style={{ fontSize: '13px', fontWeight: 500, color: '#475569' }}>密码</label>
            <input
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="输入密码"
              style={{
                height: '40px',
                padding: '0 14px',
                fontSize: '14px',
                borderRadius: '12px',
                border: '1px solid rgba(148,163,184,0.25)',
                background: 'rgba(255,255,255,0.6)',
                outline: 'none',
                color: '#1e293b',
                transition: 'border-color 0.2s',
              }}
              onFocus={(e) => { e.currentTarget.style.borderColor = 'rgba(99,102,241,0.4)'; }}
              onBlur={(e) => { e.currentTarget.style.borderColor = 'rgba(148,163,184,0.25)'; }}
            />
          </div>

          {/* Confirm password (register only) */}
          {mode === 'register' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
              <label style={{ fontSize: '13px', fontWeight: 500, color: '#475569' }}>确认密码</label>
              <input
                type="password"
                value={confirmPassword}
                onChange={(e) => setConfirmPassword(e.target.value)}
                placeholder="再次输入密码"
                style={{
                  height: '40px',
                  padding: '0 14px',
                  fontSize: '14px',
                  borderRadius: '12px',
                  border: '1px solid rgba(148,163,184,0.25)',
                  background: 'rgba(255,255,255,0.6)',
                  outline: 'none',
                  color: '#1e293b',
                  transition: 'border-color 0.2s',
                }}
                onFocus={(e) => { e.currentTarget.style.borderColor = 'rgba(99,102,241,0.4)'; }}
                onBlur={(e) => { e.currentTarget.style.borderColor = 'rgba(148,163,184,0.25)'; }}
              />
            </div>
          )}

          {/* Error */}
          {error && (
            <div style={{
              fontSize: '13px',
              color: '#ef4444',
              background: 'rgba(239,68,68,0.08)',
              padding: '8px 12px',
              borderRadius: '10px',
            }}>
              {error}
            </div>
          )}

          {/* Submit */}
          <button
            type="submit"
            disabled={submitting}
            style={{
              height: '42px',
              borderRadius: '12px',
              border: 'none',
              background: '#1e293b',
              color: '#fff',
              fontSize: '14px',
              fontWeight: 500,
              cursor: submitting ? 'not-allowed' : 'pointer',
              opacity: submitting ? 0.7 : 1,
              transition: 'opacity 0.15s',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              gap: '8px',
            }}
          >
            {submitting && <Loader2 size={16} className="animate-spin" />}
            {mode === 'login' ? '登录' : '注册'}
          </button>
        </form>

        {/* Toggle mode */}
        <div style={{ textAlign: 'center', marginTop: '16px', fontSize: '13px', color: '#94a3b8' }}>
          {mode === 'login' ? (
            <>
              还没有账号？{' '}
              <button
                onClick={() => { setMode('register'); setError(''); }}
                style={{
                  background: 'none', border: 'none', color: '#6366f1',
                  cursor: 'pointer', fontWeight: 500, fontSize: '13px', padding: 0,
                }}
              >
                注册
              </button>
            </>
          ) : (
            <>
              已有账号？{' '}
              <button
                onClick={() => { setMode('login'); setError(''); }}
                style={{
                  background: 'none', border: 'none', color: '#6366f1',
                  cursor: 'pointer', fontWeight: 500, fontSize: '13px', padding: 0,
                }}
              >
                登录
              </button>
            </>
          )}
        </div>
      </DialogContent>
    </Dialog>
  );
}
